"""Synthetic results and temporary private databases; no host or supplier calls."""

from contextlib import closing
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
import asyncio
import os
import sqlite3
import tempfile
import unittest

from PIL import Image

from test_admission_safety import mod
from test_gif import gif
import gallery


class Gallery(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / 'gallery/gallery.sqlite3'
        self.disk = self.enterContext(patch('shutil.disk_usage', return_value=SimpleNamespace(free=2**36)))
        self.image = gif()

        class Bot(mod.NekoDraw):
            config = mod.PluginConfig()
            ctx = SimpleNamespace(logger=Mock(), paths=SimpleNamespace(data_dir=self.root))

        self.bot = Bot()
        self.task = mod.DrawTask('task', 'stream', 'private instructions', 'user')
        self.bot._generate = AsyncMock(return_value=(self.image, 'gemini'))
        self.bot._send = AsyncMock()

    def query(self, sql):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute(sql).fetchall()

    def store(self, image):
        status = gallery.archive(self.root, image, 123, 'life', 'model', 'session', '', 'cat', 10)
        self.assertEqual(self.query("SELECT value FROM state WHERE key='last_error'"), [(status,)])
        return status

    def test_assets_quota_and_recovery(self):
        self.assertEqual(self.store(self.image), '')
        if os.name == 'posix':
            self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(self.path.parent.stat().st_mode & 0o777, 0o700)
        out = BytesIO()
        Image.new('RGBA', (1200, 600)).save(out, 'PNG')
        png = out.getvalue()
        with patch.object(gallery, 'LIMIT', len(self.image) + len(png)):
            self.assertEqual(self.store(png), 'full')
            self.assertEqual(self.store(self.image), '')
        self.disk.return_value.free = gallery.RESERVE - 1
        self.assertEqual(self.store(png), 'low_disk')
        self.assertEqual(self.query('SELECT original FROM assets'), [(self.image,)])
        self.assertEqual(self.query('SELECT count(distinct id) FROM works'), [(2,)])
        self.disk.return_value.free = 2**36
        self.assertEqual(self.store(b'bad'), 'error')
        self.assertEqual(self.store(png), '')
        thumb, = self.query("SELECT thumb FROM assets WHERE mime='image/png'")[0]
        with Image.open(BytesIO(thumb)) as preview:
            self.assertEqual((preview.format, preview.size), ('JPEG', (480, 240)))

    def test_failed_work_rolls_back_asset(self):
        self.store(self.image)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("CREATE TRIGGER reject BEFORE INSERT ON works BEGIN SELECT RAISE(ABORT,'stop'); END")
        out = BytesIO()
        Image.new('RGB', (2, 2)).save(out, 'JPEG')
        self.assertEqual(self.store(out.getvalue()), 'error')
        self.assertEqual(self.query('SELECT original FROM assets'), [(self.image,)])

    async def test_opt_in_and_generation_unknown(self):
        await self.bot._execute_task(self.task)
        self.assertFalse(self.path.parent.exists())
        self.bot.config.gallery.enabled = True
        self.bot._generate.side_effect = mod.GenerationUncertain('unknown')
        await self.bot._execute_task(self.task)
        self.assertEqual(self.task.status, 'unknown')
        self.bot._send.assert_awaited_once()
        self.assertFalse(self.path.parent.exists())

    async def test_send_failure_keeps_only_result_and_display_prompt(self):
        self.bot.config.gallery.enabled = True
        self.bot.config.gemini.model = 'actual-model'
        self.bot.config.openai.api_key = 'key-value'
        self.task.display_prompt = 'cat key-value https://private.invalid/x bearer hidden'
        self.task.kind = 'edit'
        self.task.images = [b'private source']
        await self.bot.cache_source_images({'session_id': 'stream', 'message_info': {'group_info': {'group_name': '群'}}})
        self.bot._send.side_effect = RuntimeError('send')
        await self.bot._execute_task(self.task)
        self.assertEqual(self.task.status, 'unknown')
        self.bot._send.assert_awaited_once()
        self.bot._generate.assert_awaited_once()
        self.assertEqual(self.query('SELECT hash,mime,width,height,size,original FROM assets'),
                         [(sha256(self.image).hexdigest(), 'image/gif', 3, 2, len(self.image), self.image)])
        self.assertEqual(self.query('SELECT kind,model,stream_id,chat_name,prompt,favorite,share_hash,share_until FROM works'),
                         [('edit', 'actual-model', 'stream', '群', 'cat *** *** ***', 0, '', 0)])
        identifier, duration = self.query('SELECT id,duration_ms FROM works')[0]
        self.assertRegex(identifier, '^[0-9a-f]{32}$')
        self.assertGreaterEqual(duration, 0)

    async def test_archive_error_does_not_retry_or_block_send(self):
        self.bot.config.gallery.enabled = True
        with patch.object(mod, 'archive', side_effect=OSError('private')):
            await self.bot._execute_task(self.task)
        self.assertEqual(self.task.status, 'succeeded')
        self.bot._send.assert_awaited_once()
        self.bot._generate.assert_awaited_once()
        self.assertNotIn('private', str(self.bot.ctx.logger.warning.call_args))

    async def test_archive_cancellation_propagates(self):
        self.bot.config.gallery.enabled = True
        self.task.touch('running')
        with patch.object(mod, 'image_work', side_effect=asyncio.CancelledError), self.assertRaises(asyncio.CancelledError):
            await self.bot._execute_task(self.task)
        self.assertEqual(self.task.status, 'unknown')
        self.bot._send.assert_not_awaited()
