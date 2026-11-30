"""In-memory draw task state and its user/Planner feedback."""

from typing import List, Literal, Optional, Tuple
import time


DrawStatus = Literal["queued", "running", "retrying", "succeeded", "failed", "unknown"]
_ACTIVE_STATUSES = {"queued", "running", "retrying"}
_TERMINAL_STATUSES = {"succeeded", "failed", "unknown"}
_STATUS_LABELS = {
    "queued": "排队",
    "running": "生成中",
    "retrying": "重试中",
    "succeeded": "已发送",
    "failed": "失败",
    "unknown": "结果未知（不自动重试或补发）",
}
_PLANNER_STATUS = {
    "queued": "已提交，尚未开始。",
    "running": "正在执行。",
    "retrying": "正在重试。",
    "succeeded": "已完成，图片发送接口已确认发送。不要再说还在画或等待出图；无需重复发送或仅为宣告完成而刷屏。",
    "failed": (
        "已失败或取消，不在排队，也不会继续执行。"
        "错误摘录可按需查询 neko_draw_status（长说明会标记截断，并非完整接口原文）；不要仅因这条状态重复道歉或重新生成。"
    ),
    "unknown": "外部执行或图片发送结果未知，不自动重试、换工具重画或补发；不要声称成功或确定失败。",
}


def error_excerpt(text: str, limit: int) -> str:
    """Bound already-redacted diagnostics without silently hiding the cut."""
    marker = "…[已截断]"
    return text if len(text) <= limit else text[:limit - len(marker)] + marker


class DrawTask:
    """一次生图的进度。只放在内存里，重启后清空。"""

    def __init__(self, task_id: str, stream_id: str, prompt: str, user_id: str, *, generation: int = 0) -> None:
        now = time.time()
        self.task_id = task_id
        self.stream_id = stream_id
        self.prompt = prompt
        self.display_prompt = prompt
        self.user_id = user_id
        self.generation = generation
        self.status: DrawStatus = "queued"
        self.images: List[bytes] = []
        self.attempt = 0
        self.max_attempts = 1
        self.provider = ""
        self.error = ""
        self.started = now
        self.updated = now
        self.terminal_at: Optional[float] = None
        self.terminal_hint_used = False
        self.completion_attempted = False
        self.admission_deadline: Optional[float] = None
        self.life_policy = None
        self.aspect_ratio: Optional[str] = None
        self.aspect_ratio_automatic = False
        self.aspect_ratio_origin = "配置默认"
        self.aspect_ratio_feedback = ""
        self.source_canvas: Optional[Tuple[int, int]] = None

    @property
    def is_active(self) -> bool:
        return self.status in _ACTIVE_STATUSES

    @property
    def is_terminal(self) -> bool:
        return self.status in _TERMINAL_STATUSES

    def touch(
        self,
        status: DrawStatus,
        *,
        attempt: Optional[int] = None,
        provider: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        if status in _TERMINAL_STATUSES and not self.is_terminal:
            self.terminal_at = time.monotonic()
            self.terminal_hint_used = False
        self.status = status
        self.updated = time.time()
        if attempt is not None:
            self.attempt = attempt
        if provider is not None:
            self.provider = provider
        if error is not None:
            self.error = error

    def summary(self) -> str:
        lines = [
            f"任务 {self.task_id}",
            f"状态：{_STATUS_LABELS[self.status]}（第 {max(self.attempt, 1)}/{self.max_attempts} 次）",
            f"提示词：{self.display_prompt[:80]}",
        ]
        if self.provider:
            lines.append(f"接口：{self.provider}")
        if self.aspect_ratio:
            lines.append(f"画幅请求：{self.aspect_ratio}（{self.aspect_ratio_origin}）；" +
                         (self.aspect_ratio_feedback or "按后端能力映射，chat仅构图建议，不保证尺寸"))
        if self.error:
            lines.append(f"原因：{error_excerpt(self.error, 180)}")
        return "\n".join(lines)

    def planner_hint(self) -> Optional[str]:
        if self.is_terminal and (
            self.terminal_hint_used or self.terminal_at is None or time.monotonic() >= self.terminal_at + 900
        ):
            return None
        state = f"任务 {self.task_id}：{_PLANNER_STATUS[self.status]}"
        if self.aspect_ratio:
            state += f" 画幅请求{self.aspect_ratio}；" + (
                self.aspect_ratio_feedback or "按后端映射，chat仅构图建议，不保证尺寸"
            ) + "。"
        return state + "\n这是本聊天在本次规划请求前核实的状态，优先于旧的排队/提交回执；不构成新的生图请求。"

    def completion_intent(self, outcome: str) -> str:
        if self.status == "succeeded":
            follow_up = "原会话已有图片，没有需要补充的内容时可以安静收尾。"
        elif self.status == "unknown":
            follow_up = "如果对方还在等结果，只在原会话说明哪个环节没有确认。"
        else:
            follow_up = "如果对方还在等结果，可在原会话简短说明。"
        return (
            f"绘图任务 {self.task_id} 已结束：{outcome}{follow_up}"
            "这是本次绘图的结果反馈，无需再查状态，不要据此重画或补发。"
        )
