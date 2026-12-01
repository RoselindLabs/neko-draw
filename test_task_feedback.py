import asyncio
import importlib.util
import json
import pathlib
import sys
import types
import unittest
from unittest.mock import AsyncMock, Mock
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec('maibot_sdk'), 'requires MaiBot SDK')
class TaskFeedback(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = pathlib.Path(__file__).parent
        pkg = types.ModuleType('draw_feedback_test'); pkg.__path__ = [str(root)]; sys.modules[pkg.__name__] = pkg
        spec = importlib.util.spec_from_file_location('draw_feedback_test.plugin', root/'plugin.py')
        mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
        self.mod = mod
        class Bot(mod.NekoDraw):
            config = mod.PluginConfig()
            ctx = types.SimpleNamespace(logger=Mock())
        self.bot = object.__new__(Bot)
        self.wake = AsyncMock(return_value={'success': True, 'queued': True})
        self.bot.ctx.maisaka = types.SimpleNamespace(proactive=types.SimpleNamespace(trigger=self.wake))
        self.bot._tasks = {}; self.bot._latest_by_stream = {}; self.bot._runners = {}
        self.task = mod.DrawTask('1234abcd', 'chat-a', 'test prompt', 'user')
        self.bot._remember_task(self.task)

    def _assert_terminal_wake(self, task, outcome):
        self.wake.assert_awaited_once()
        payload = self.wake.await_args.kwargs
        self.assertIn(outcome, payload['intent'])
        self.assertEqual(payload['intent'], f'绘图任务 {task.task_id}：{task.outcome}')
        self.assertTrue(payload['reason'])
        self.wake.assert_called_once_with(
            stream_id=task.stream_id,
            intent=payload['intent'],
            reason=payload['reason'],
            metadata={'draw_task_id': task.task_id, 'draw_status': task.status},
        )

    async def test_current_and_legacy_snapshots_replace_old_queue_state(self):
        for key in ('items', 'messages'):
            self.task.touch('queued')
            payload = {'session_id':'chat-a', key:[]}
            payload = (await self.bot.configure_planner(**payload))['modified_kwargs']
            self.assertIn('尚未开始', json.dumps(payload, ensure_ascii=False))
            self.task.touch('succeeded')
            payload = (await self.bot.configure_planner(**payload))['modified_kwargs']
            self.assertIn('已完成', json.dumps(payload, ensure_ascii=False))
            payload = (await self.bot.configure_planner(**payload))['modified_kwargs']
            self.assertEqual(payload[key], [])
            self.assertIsNone(await self.bot.configure_planner(**payload))

    async def test_failure_remains_visible_on_subsequent_planner_calls(self):
        self.task.touch('failed', error=self.bot._policy_feedback('', 'HTTP 400：{"error":{"message":"openai_error"}}'))
        result = await self.bot.configure_planner(session_id='chat-a', items=[])
        text = json.dumps(result, ensure_ascii=False)
        self.assertIn('已失败或取消', text)
        self.assertNotIn('有时是提示词被拦截', text)
        self.assertIn('原因不明', self.bot._status_text('chat-a'))
        self.assertIsNone(await self.bot.configure_planner(session_id='chat-a', items=[]))
        self.assertIsNone(await self.bot.configure_planner(session_id='chat-b', items=[]))

    async def test_send_confirmation_controls_terminal_status_and_wake(self):
        from maibot_sdk.context import PluginContext
        from test_tool_context import SOURCE_PNG, tool_context

        entered, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def rpc(method, plugin_id, payload):
            self.assertEqual((method, plugin_id), ('cap.call', 'neko.draw'))
            calls.append(payload)
            if payload['capability'] == 'send.image':
                entered.set()
                await release.wait()
                return {'success': True}
            self.assertEqual(payload['capability'], 'maisaka.proactive.trigger')
            return {'success': True, 'queued': True}

        async def generate(prompt, task):
            task.touch('running')
            return SOURCE_PNG, 'openai'

        self.bot.ctx = PluginContext('neko.draw', rpc_call=rpc)
        self.bot._generate = generate
        submitted = await self.bot.draw(
            prompt='draw this scene', _host_context=tool_context('draw-request'), stream_id='foreign',
        )
        self.assertTrue(submitted['success'])
        task = self.bot._latest_task('draw-request')
        runner = self.bot._runners[task.task_id]
        try:
            await asyncio.wait_for(entered.wait(), 2)
            self.assertEqual(task.status, 'running')
            self.assertEqual([call['capability'] for call in calls], ['send.image'])
        finally:
            release.set()
            await runner
        self.assertEqual(task.status, 'succeeded')
        self.assertEqual([call['capability'] for call in calls], ['send.image', 'maisaka.proactive.trigger'])
        sent, wake = (call['args'] for call in calls)
        self.assertEqual(sent['stream_id'], task.stream_id)
        self.assertTrue(sent['sync_to_maisaka_history'])
        self.assertEqual(wake['stream_id'], task.stream_id)
        self.assertEqual(wake['metadata'], {'draw_task_id': task.task_id, 'draw_status': 'succeeded'})
        self.assertIn('图片已发送', wake['intent'])

    async def test_wake_rpc_error_keeps_confirmed_result_without_retry(self):
        self.bot._generate = AsyncMock(return_value=(b'image', 'openai'))
        self.bot._send = AsyncMock(return_value=None)
        self.wake.side_effect = TimeoutError('wake RPC timed out')
        await self.bot._run_task(self.task)
        await self.bot._notify_completion(self.task)
        self.assertEqual(self.task.status, 'succeeded')
        self.assertEqual(self.task.error, '')
        self.bot._generate.assert_awaited_once()
        self.bot._send.assert_awaited_once()
        self._assert_terminal_wake(self.task, '图片已发送')

    async def test_reload_cancels_draw_or_wake_without_replay(self):
        self.bot._session = None
        for phase, status, send_count in (
            ('generation', 'unknown', 0),
            ('send', 'unknown', 1),
            ('wake', 'succeeded', 1),
        ):
            with self.subTest(phase=phase):
                self.bot._generate = AsyncMock(return_value=(b'image', 'openai'))
                self.bot._send = AsyncMock(return_value=None)
                self.wake.reset_mock(side_effect=True)
                blocked = {'generation': self.bot._generate, 'send': self.bot._send, 'wake': self.wake}[phase]
                entered, release = asyncio.Event(), asyncio.Event()

                async def pause(*args, **kwargs):
                    entered.set()
                    await release.wait()
                    return blocked.return_value

                blocked.side_effect = pause
                task = self.bot._start_task('reload-chat', 'test prompt', 'user')
                runner = self.bot._runners[task.task_id]
                task.touch('running')  # The generation stub skips the provider's progress update.
                try:
                    await asyncio.wait_for(entered.wait(), 2)
                    self.assertEqual(task.status, 'succeeded' if phase == 'wake' else 'running')
                    if phase == 'wake':
                        for n in range(self.mod.MAX_ADMITTED - 1):
                            self.assertTrue(self.bot._reserve(f'other-{n}'))
                        self.assertFalse(self.bot._reserve('over-capacity'))
                        self.bot._reservations.clear()
                    await asyncio.wait_for(self.bot.on_config_update('', {}, 'test'), 2)
                    self.assertTrue(runner.cancelled())
                finally:
                    release.set()
                    if not runner.done():
                        runner.cancel()
                    await asyncio.gather(runner, return_exceptions=True)

                self.assertEqual(task.status, status)
                self.bot._generate.assert_awaited_once()
                self.assertEqual(self.bot._send.await_count, send_count)
                if phase == 'wake':
                    self.assertEqual(task.error, '')
                    self._assert_terminal_wake(task, '图片已发送')
                else:
                    self.wake.assert_not_called()

    async def test_life_task_does_not_wake_planner(self):
        await self.bot.on_load()
        self.bot.config.life.enabled = True
        self.bot.config.life.sessions = [self.task.stream_id]
        self.task.life_policy = self.mod.life_target_policy(self.bot.config.life)
        self.bot._generate = AsyncMock(return_value=(b'image', 'openai'))
        self.bot._send = AsyncMock(return_value=None)
        await self.bot._run_task(self.task)
        self.assertEqual(self.task.status, 'succeeded')
        self.bot._send.assert_awaited_once()
        self.wake.assert_not_called()

    async def test_uncertain_transport_never_retries_or_falls_back(self):
        import aiohttp

        self.bot.config.general.retry_times = 3
        self.bot.config.general.fallback_provider = 'gemini'
        self.bot.config.openai.mode = 'auto'
        self.bot._preferred_openai_mode = ''
        for error in [asyncio.TimeoutError(), aiohttp.ServerDisconnectedError(), self.mod.GenerationUncertain('HTTP 502')]:
            self.bot._openai_images = AsyncMock(side_effect=error)
            self.bot._openai_chat = AsyncMock()
            self.bot._gemini = AsyncMock()
            with self.assertRaises(self.mod.GenerationUncertain):
                await self.bot._generate('test', self.task)
            self.bot._openai_images.assert_awaited_once()
            self.bot._openai_chat.assert_not_awaited()
            self.bot._gemini.assert_not_awaited()

    async def test_explicit_rate_limit_still_retries_with_redacted_log(self):
        self.bot.config.general.retry_times = 1
        self.bot.config.openai.api_key = 'private-test-key'
        call = AsyncMock(side_effect=[self.mod.GenerationNotSubmitted('HTTP 429：private-test-key'), b'image'])
        with patch.object(self.mod.asyncio, 'sleep', AsyncMock()):
            self.assertEqual(await self.bot._call_with_retry(self.task, 'test', call), b'image')
        self.assertEqual(call.await_count, 2)
        self.assertNotIn('private-test-key', str(self.bot.ctx.logger.info.call_args_list))

    async def test_http_timeout_and_server_errors_are_uncertain_on_both_post_routes(self):
        for status in [408, 500, 502, 503, 504]:
            response = types.SimpleNamespace(status=status)
            context = AsyncMock()
            context.__aenter__.return_value = response
            self.bot._http = AsyncMock(return_value=types.SimpleNamespace(post=Mock(return_value=context)))
            with patch.object(self.mod, 'read_response', AsyncMock(return_value=b'upstream error')):
                with self.assertRaises(self.mod.GenerationUncertain):
                    await self.bot._post_json('https://example.com', {}, {}, '')
                self.bot.config.openai.api_key = 'synthetic'
                with patch.object(self.mod, 'mime_type', return_value='image/png'):
                    with self.assertRaises(self.mod.GenerationUncertain):
                        await self.bot._openai_images('edit', self.bot.config.openai, [b'synthetic'])

    async def test_unknown_generation_and_sending_have_distinct_wakes(self):
        self.bot._generate = AsyncMock(side_effect=self.mod.GenerationUncertain('supplier unknown'))
        self.bot._send = AsyncMock()
        self.task.images = [b'secret']
        await self.bot._run_task(self.task)
        self.assertEqual(self.task.status, 'unknown')
        self.assertEqual(self.task.images, [])
        self.bot._send.assert_not_awaited()
        response = await self.bot.configure_planner(session_id='chat-a', items=[])
        self.assertIn(f'任务 {self.task.task_id}：出图结果未确认。', str(response))
        self._assert_terminal_wake(self.task, '出图结果未确认')

        self.wake.reset_mock()
        task = self.mod.DrawTask('87654321', self.task.stream_id, 'another prompt', 'user')
        self.bot._remember_task(task)
        self.bot._generate = AsyncMock(return_value=(b'image', 'fake'))
        send_error = 'delivery failed: '.ljust(500, 'x')
        self.bot._send = AsyncMock(side_effect=RuntimeError(send_error))
        await self.bot._run_task(task)
        self.assertEqual(task.status, 'unknown')
        self.assertIn('状态：结果未确认', task.summary())
        response = await self.bot.configure_planner(session_id='chat-a', items=[])
        self.assertIn(f'任务 {task.task_id}：图已生成，发送结果未确认。', str(response))
        self.assertIn('delivery failed', task.error)
        self.assertLessEqual(len(task.error), 500)
        self._assert_terminal_wake(task, '图已生成，发送结果未确认')

    async def test_internal_reference_instructions_not_used_for_history_or_summary(self):
        self.task.prompt = 'internal reference rules'
        self.task.display_prompt = '窗边阅读'
        self.bot._generate = AsyncMock(return_value=(b'image', 'fake'))
        self.bot._send = AsyncMock()
        await self.bot._run_task(self.task)
        self.bot._generate.assert_awaited_once_with('internal reference rules', self.task)
        self.bot._send.assert_awaited_once_with(b'image', 'chat-a', '窗边阅读')
        self.assertNotIn('internal reference rules', self.task.summary())

    async def test_disabled_command_and_planner_do_not_start_or_advertise_drawing(self):
        self.bot.config.plugin.enabled = False
        self.bot.config.command.allowed_user_ids = ['123']
        self.bot._start_task = Mock()
        from test_tool_context import command_context
        result = await self.bot.cmd_draw(**command_context('chat-a'), matched_groups={'payload':'cat'})
        self.assertFalse(result[0])
        self.bot._start_task.assert_not_called()
        self.assertIsNone(await self.bot.configure_planner(session_id='chat-a', messages=[{'role':'user','content':'帮我画一张图'}]))

    async def test_lost_state_after_reload_does_not_repeat_old_receipt(self):
        self.bot._tasks.clear(); self.bot._latest_by_stream.clear()
        result = await self.bot.configure_planner(session_id='chat-a', messages=[
            {'role':'tool', 'content':'neko_edit_image 提交成功；状态：排队'}])
        self.assertIsNone(result)
        self.assertEqual(self.bot._status_text('chat-a'), '本聊天没有可查的绘图任务。')

    async def test_expiry_dual_payload_and_new_task(self):
        self.task.touch('failed', error='private details')
        with patch.object(self.mod.time, 'monotonic', return_value=self.task.terminal_at + 900):
            self.assertIsNone(await self.bot.configure_planner(session_id='chat-a', items=[], messages=[]))
        self.assertFalse(self.task.terminal_hint_used)
        result = await self.bot.configure_planner(session_id='chat-a', items=[], messages=[])
        self.assertEqual(len(result['modified_kwargs']['items']), 1)
        self.assertEqual(len(result['modified_kwargs']['messages']), 1)
        self.assertNotIn('private details', json.dumps(result))
        cleaned = await self.bot.configure_planner(**result['modified_kwargs'])
        self.assertEqual(cleaned['modified_kwargs']['items'], [])
        self.assertEqual(cleaned['modified_kwargs']['messages'], [])
        new = self.mod.DrawTask('new-task', 'chat-a', 'new prompt', 'user')
        self.bot._remember_task(new)
        new.touch('succeeded')
        self.assertIsNotNone(await self.bot.configure_planner(session_id='chat-a', items=[]))

    async def test_cleanup_preserves_user_tool_and_other_system(self):
        marker = '[neko.draw 当前任务状态]'
        self.bot._tasks.clear()
        keep = [{'item_type': 'UserMessageItem', 'parts': [{'text': marker}]},
                {'item_type': 'ToolOutputItem', 'content': '状态：排队'}, self.bot._system_item('other '+marker)]
        result = await self.bot.configure_planner(session_id='chat-a', items=[self.bot._system_item(marker+' old'), *keep])
        self.assertEqual(result['modified_kwargs']['items'], keep)

    async def test_no_payload_does_not_consume_terminal_hint(self):
        self.task.touch('succeeded')
        self.assertIsNone(await self.bot.configure_planner(session_id='chat-a'))
        self.assertFalse(self.task.terminal_hint_used)

    def test_eviction_cleans_latest_reference(self):
        self.task.touch('failed')
        for n in range(31):
            task = self.mod.DrawTask(str(n), 'other-'+str(n), 'prompt', 'user')
            task.touch('succeeded')
            self.bot._remember_task(task)
        self.assertNotIn('chat-a', self.bot._latest_by_stream)

    def test_error_evidence_is_preserved_without_inventing_cause(self):
        for raw, evidence in (
            ('HTTP 400：{"error":{"message":"openai_error"}}', 'openai_error'),
            ('HTTP 400：{"error":{"code":"openai_error"}}', 'openai_error'),
            ('HTTP 400：broken JSON', None),
        ):
            with self.subTest(raw=raw):
                text = self.bot._policy_feedback('prompt', raw)
                self.assertTrue(text.startswith('HTTP 400：'))
                self.assertIn('原因不明', text)
                if evidence is not None:
                    self.assertIn(evidence, text)
                self.assertNotIn('有时是提示词被拦截', text)
                self.assertNotIn('修改提示词后重新生成', text)
                self.assertNotIn('只试一次', text)
        specific = self.bot._policy_feedback('', 'HTTP 400：{"error":{"message":"Invalid size: 999x999"}}')
        self.assertTrue(specific.startswith('HTTP 400：'))
        self.assertIn('Invalid size: 999x999', specific)
        self.assertNotIn('原因不明', specific)

    async def test_http_400_dimensions_survive_status_and_long_json_stays_bounded(self):
        from test_tool_context import command_context, tool_context

        secret = 'synthetic-secret'
        self.bot.config.openai.api_key = secret
        self.bot.config.command.allowed_user_ids = ['123']
        detail_start = 'Image dimensions rejected by configured route.'
        dimensions = 'Allowed dimensions are 1024x1024, 1536x1024, or 1024x1536.'
        # The actionable sizes are beyond the old 300-character cutoff.
        detail = f'{detail_start} ' + 'x' * 300 + f' Trace: {secret}. {dimensions}'
        redacted_detail = detail.replace(secret, '***')
        for index, suffix in enumerate(('', '\n"\\' * 400)):
            with self.subTest(oversize=bool(suffix)):
                cut_count = 1 if suffix else 0
                raw = json.dumps({'error': {'message': detail + suffix}}).encode()
                bounded = self.bot._error_text(raw)
                self.assertLessEqual(len(bounded), 500)
                bounded_detail = json.loads(bounded)['error']['message']
                self.assertIn(redacted_detail, bounded_detail)
                self.assertNotIn(secret, bounded)
                self.assertEqual(bounded_detail.count('[已截断]'), cut_count)

                task = self.mod.DrawTask(f'{index:08x}', 'chat-a', 'test prompt', 'user')
                self.bot._remember_task(task)
                self.wake.reset_mock()
                self.bot._generate = AsyncMock(side_effect=self.mod.PromptRejected('HTTP 400：' + bounded))
                self.bot._send = AsyncMock()
                await self.bot._run_task(task)
                self.assertEqual(task.status, 'failed')
                self.assertLessEqual(len(task.error), 500)
                self.assertIn(bounded_detail, task.error)

                result = await self.bot.draw_status(_host_context=tool_context('chat-a'))
                self.assertTrue(result['success'])
                text = result['content']
                self.assertIn(task.error, text)
                self.assertNotIn(secret, text)
                self.assertEqual(text.count('[已截断]'), cut_count)
                command = await self.bot.cmd_draw(
                    **command_context('chat-a'), matched_groups={'payload': '状态'},
                )
                self.assertEqual(command, (True, text, True))
                self.bot._generate.assert_awaited_once_with(task.prompt, task)
                self.bot._send.assert_not_awaited()

                self._assert_terminal_wake(task, 'HTTP 400')
                planner = await self.bot.configure_planner(session_id='chat-a', items=[])
                self.assertIn('生图接口拒绝了请求（HTTP 400）。', str(planner))
                summary = task.summary()
                self.assertNotIn('HTTP 400：', summary)
                for automatic in (summary, str(self.wake.await_args.kwargs), str(planner)):
                    self.assertNotIn(detail_start, automatic)
                    self.assertNotIn(dimensions, automatic)
                    self.assertNotIn(secret, automatic)

    async def test_admission_busy_explains_existing_task_or_global_capacity(self):
        from test_tool_context import tool_context

        self.bot._start_task = Mock()
        for status in ('queued', 'running', 'retrying'):
            self.task.touch(status)
            for handler, args in ((self.bot.draw, {'prompt': 'cat'}),
                                  (self.bot.edit_image, {'prompt': 'edit', 'source_message_id': 'm'})):
                result = await handler(**args, _host_context=tool_context('chat-a'))
                self.assertFalse(result['success'])
                self.assertIn(self.task.task_id, result['content'])
                self.assertIn(self.task.summary(), result['content'])
                self.assertEqual(result['content'], '本聊天已有绘图任务，本次未提交。\n' + self.task.summary())
                self.assertNotIn('全局', result['content'])
        self.task.touch('failed')
        self.assertTrue(self.bot._reserve('chat-a'))
        result = await self.bot.draw(prompt='cat', _host_context=tool_context('chat-a'))
        self.assertIn('正在准备', result['content'])
        self.assertIn('chat-a', self.bot._reservations)  # Refusal must not free the original reservation.
        self.bot._reservations.clear()
        for n in range(self.mod.MAX_ADMITTED):
            self.assertTrue(self.bot._reserve(f'other-{n}'))
        result = await self.bot.draw(prompt='cat', _host_context=tool_context('chat-a'))
        self.assertIn('全局任务容量已满，本次未提交', result['content'])
        self.assertNotIn(self.task.task_id, result['content'])
        self.assertEqual(len(self.bot._reservations), self.mod.MAX_ADMITTED)
        self.bot._start_task.assert_not_called()
