"""
Human-in-the-Loop（人机协作）模块。

实现高风险操作的断点机制，在 Agent 执行危险操作前暂停，
等待用户确认或修改后再继续执行。
"""

from __future__ import annotations

import enum
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


class RiskLevel(enum.IntEnum):
    """
    操作风险等级。

    工具调用前根据风险等级决定是否需要人工审批：
    - LOW: 自动执行（如查询、搜索）
    - MEDIUM: 记录日志但自动执行（如文件读取）
    - HIGH: 需要用户确认（如文件写入、代码执行）
    - CRITICAL: 必须用户确认且展示详细信息（如删除、发送邮件）
    """
    LOW = 0
    MEDIUM = 1
    HIGH = 2
    CRITICAL = 3


# 风险等级对应的标签（用于展示）
RISK_LABELS = {
    RiskLevel.LOW: "低风险",
    RiskLevel.MEDIUM: "中风险",
    RiskLevel.HIGH: "高风险",
    RiskLevel.CRITICAL: "严重风险",
}


@dataclass
class ApprovalRequest:
    """
    人工审批请求。

    当 Agent 准备执行高风险操作时，生成此请求对象，
    包含操作详情供用户审查。
    """
    request_id: str                          # 唯一请求 ID
    tool_name: str                           # 即将调用的工具名称
    risk_level: RiskLevel                    # 风险等级
    action_input: dict[str, Any]             # 工具参数
    reason: str = ""                         # Agent 解释为什么要执行此操作
    context: str = ""                        # 上下文摘要
    timestamp: float = 0.0                   # 请求时间
    status: str = "pending"                  # pending / approved / rejected / modified

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()

    def to_display(self) -> str:
        """生成用户可读的审批提示文本"""
        risk_label = RISK_LABELS.get(self.risk_level, "未知")
        parts = [
            f"## 人工审批请求 [{risk_label}]",
            f"",
            f"**工具**: {self.tool_name}",
            f"**参数**: {json.dumps(self.action_input, ensure_ascii=False, indent=2)}",
        ]
        if self.reason:
            parts.append(f"**原因**: {self.reason}")
        if self.context:
            parts.append(f"**上下文**: {self.context[:300]}")
        parts.extend([
            f"",
            f"请回复: [y] 批准 / [n] 拒绝 / [m] 修改参数",
        ])
        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典"""
        return {
            "request_id": self.request_id,
            "tool_name": self.tool_name,
            "risk_level": self.risk_level.value,
            "action_input": self.action_input,
            "reason": self.reason,
            "context": self.context,
            "timestamp": self.timestamp,
            "status": self.status,
        }


class ApprovalPolicy:
    """
    审批策略。

    定义不同风险等级的默认处理方式。
    """

    def __init__(
        self,
        auto_approve_up_to: RiskLevel = RiskLevel.MEDIUM,
        require_confirmation_from: RiskLevel = RiskLevel.HIGH,
    ):
        """
        初始化审批策略。

        Args:
            auto_approve_up_to: 低于等于此等级的操作自动批准
            require_confirmation_from: 高于此等级的操作需要人工确认
        """
        self._auto_threshold = auto_approve_up_to
        self._confirm_threshold = require_confirmation_from

    def needs_approval(self, risk_level: RiskLevel) -> bool:
        """
        判断是否需要人工审批。

        Args:
            risk_level: 操作的风险等级

        Returns:
            True 表示需要人工确认
        """
        return risk_level.value > self._auto_threshold.value

    def auto_approve(self, risk_level: RiskLevel) -> bool:
        """判断是否可以自动批准"""
        return not self.needs_approval(risk_level)


class HumanLoopManager:
    """
    人机协作管理器。

    管理审批请求的生成、分发和响应收集。
    支持同步（CLI）和异步（API/SDK）两种交互模式。
    """

    def __init__(
        self,
        policy: Optional[ApprovalPolicy] = None,
        approval_callback: Optional[Callable[[ApprovalRequest], bool]] = None,
    ):
        """
        初始化人机协作管理器。

        Args:
            policy: 审批策略，默认 MEDIUM 以下自动批准
            approval_callback: 自定义审批回调函数。
                接收 ApprovalRequest，返回 True(批准) 或 False(拒绝)。
                如果为 None，使用内置的 CLI 交互式审批。
        """
        self._policy = policy or ApprovalPolicy()
        self._callback = approval_callback
        self._request_history: list[ApprovalRequest] = []
        self._request_counter = 0
        self._pending_request: Optional[ApprovalRequest] = None
        logger.info("HumanLoopManager 初始化 (auto_approve_up_to=%s)", self._policy._auto_threshold.name)

    def check_and_request(
        self,
        tool_name: str,
        action_input: dict[str, Any],
        risk_level: RiskLevel,
        reason: str = "",
        context: str = "",
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        """
        检查操作风险，必要时请求人工审批。

        Args:
            tool_name: 工具名称
            action_input: 工具参数
            risk_level: 风险等级
            reason: Agent 的解释
            context: 上下文

        Returns:
            (approved, modified_input) 元组：
            - approved: True 表示可以执行
            - modified_input: 如果用户修改了参数，返回修改后的参数；否则 None
        """
        # 低风险操作直接放行
        if self._policy.auto_approve(risk_level):
            logger.info(
                "自动批准: %s (risk=%s)",
                tool_name, risk_level.name,
            )
            return True, None

        # 创建审批请求
        self._request_counter += 1
        request = ApprovalRequest(
            request_id=f"req_{self._request_counter:04d}",
            tool_name=tool_name,
            risk_level=risk_level,
            action_input=action_input,
            reason=reason,
            context=context,
        )

        logger.info(
            "请求人工审批: %s (risk=%s, id=%s)",
            tool_name, risk_level.name, request.request_id,
        )

        # 请求审批
        approved = self._request_approval(request)

        # 记录历史
        self._request_history.append(request)

        return approved, None

    def _request_approval(self, request: ApprovalRequest) -> bool:
        """
        请求人工审批。

        如果设置了回调函数，使用回调；否则使用默认的 CLI 交互。
        """
        if self._callback:
            try:
                result = self._callback(request)
                request.status = "approved" if result else "rejected"
                return result
            except Exception as e:
                logger.error("审批回调异常: %s", e)
                request.status = "rejected"
                return False

        # 默认：CLI 交互式审批
        return self._cli_approval(request)

    def _cli_approval(self, request: ApprovalRequest) -> bool:
        """
        CLI 交互式审批（用于命令行模式）。

        在实际 CLI 环境中会由 main.py 覆盖此行为。
        测试和 SDK 模式下使用默认的自动拒绝。
        """
        self._pending_request = request
        logger.warning(
            "CLI 模式下需要人工审批: %s [%s] - 请通过 handle_approval() 处理",
            request.tool_name, RISK_LABELS.get(request.risk_level, ""),
        )
        # 非交互模式下默认拒绝（安全优先）
        request.status = "rejected"
        return False

    def handle_approval(self, request_id: str, approved: bool) -> bool:
        """
        处理审批响应（供外部调用）。

        Args:
            request_id: 请求 ID
            approved: 是否批准

        Returns:
            是否处理成功
        """
        request = self._pending_request
        if request is None or request.request_id != request_id:
            logger.warning("无效的审批响应: request_id=%s", request_id)
            return False

        request.status = "approved" if approved else "rejected"
        self._pending_request = None
        logger.info("审批结果: %s -> %s", request_id, request.status)
        return True

    def get_pending_request(self) -> Optional[ApprovalRequest]:
        """获取当前待处理的审批请求"""
        return self._pending_request

    def get_history(self, limit: int = 10) -> list[dict[str, Any]]:
        """获取审批历史记录"""
        return [r.to_dict() for r in self._request_history[-limit:]]

    def get_stats(self) -> dict[str, Any]:
        """获取审批统计"""
        total = len(self._request_history)
        approved = sum(1 for r in self._request_history if r.status == "approved")
        rejected = sum(1 for r in self._request_history if r.status == "rejected")
        pending = sum(1 for r in self._request_history if r.status == "pending")
        return {
            "total_requests": total,
            "approved": approved,
            "rejected": rejected,
            "pending": pending,
            "auto_approved": total - approved - rejected - pending,
        }


# 全局单例
_human_loop_manager: Optional[HumanLoopManager] = None


def get_human_loop_manager() -> HumanLoopManager:
    """获取全局人机协作管理器单例"""
    global _human_loop_manager
    if _human_loop_manager is None:
        _human_loop_manager = HumanLoopManager()
    return _human_loop_manager


def reset_human_loop_manager() -> None:
    """重置全局单例（用于测试）"""
    global _human_loop_manager
    _human_loop_manager = None