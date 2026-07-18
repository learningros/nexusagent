"""
Plan-and-Execute 计划模型。

定义任务计划的数据结构，包括计划步骤、执行状态和依赖关系。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class StepStatus(str, Enum):
    """计划步骤的执行状态"""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class PlanStep:
    """
    计划中的单个步骤。

    Attributes:
        step_id: 步骤唯一标识
        description: 步骤描述（自然语言，告诉 Agent 要做什么）
        agent: 负责执行此步骤的 Agent 名称（如 "search", "writer"）
        expected_output: 期望的输出描述
        dependencies: 依赖的前置步骤 ID 列表
        status: 当前执行状态
        result: 执行后的结果
        error: 执行失败时的错误信息
    """
    step_id: str
    description: str
    agent: str = "default"
    expected_output: str = ""
    dependencies: list[str] = field(default_factory=list)
    status: StepStatus = StepStatus.PENDING
    result: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典"""
        return {
            "step_id": self.step_id,
            "description": self.description,
            "agent": self.agent,
            "expected_output": self.expected_output,
            "dependencies": self.dependencies,
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlanStep":
        """从字典反序列化"""
        status = StepStatus.PENDING
        if "status" in data:
            status = StepStatus(data["status"])

        return cls(
            step_id=data["step_id"],
            description=data["description"],
            agent=data.get("agent", "default"),
            expected_output=data.get("expected_output", ""),
            dependencies=data.get("dependencies", []),
            status=status,
            result=data.get("result", ""),
            error=data.get("error", ""),
        )


@dataclass
class ExecutionPlan:
    """
    完整的执行计划。

    Attributes:
        goal: 用户的原始目标
        steps: 计划步骤列表（有序）
        created_at: 创建时间戳
        needs_replan: 是否需要重新规划
        replan_reason: 需要重新规划的原因
    """
    goal: str = ""
    steps: list[PlanStep] = field(default_factory=list)
    created_at: float = 0.0
    needs_replan: bool = False
    replan_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典（可持久化）"""
        return {
            "goal": self.goal,
            "steps": [s.to_dict() for s in self.steps],
            "created_at": self.created_at,
            "needs_replan": self.needs_replan,
            "replan_reason": self.replan_reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExecutionPlan":
        """从字典反序列化"""
        steps = [PlanStep.from_dict(s) for s in data.get("steps", [])]
        return cls(
            goal=data.get("goal", ""),
            steps=steps,
            created_at=data.get("created_at", 0.0),
            needs_replan=data.get("needs_replan", False),
            replan_reason=data.get("replan_reason", ""),
        )

    def to_json(self) -> str:
        """序列化为 JSON 字符串"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> "ExecutionPlan":
        """从 JSON 字符串反序列化"""
        return cls.from_dict(json.loads(json_str))

    def get_pending_steps(self) -> list[PlanStep]:
        """获取所有待执行的步骤"""
        return [s for s in self.steps if s.status == StepStatus.PENDING]

    def get_ready_steps(self) -> list[PlanStep]:
        """
        获取所有可执行的步骤（依赖已满足且状态为 PENDING）。
        用于并行执行引擎判断哪些步骤可以同时开始。
        """
        completed_ids = {s.step_id for s in self.steps if s.status == StepStatus.COMPLETED}
        ready = []
        for step in self.steps:
            if step.status != StepStatus.PENDING:
                continue
            # 检查所有依赖是否已完成
            deps_met = all(dep_id in completed_ids for dep_id in step.dependencies)
            if deps_met:
                ready.append(step)
        return ready

    def get_progress(self) -> str:
        """获取计划执行进度摘要"""
        total = len(self.steps)
        completed = sum(1 for s in self.steps if s.status == StepStatus.COMPLETED)
        failed = sum(1 for s in self.steps if s.status == StepStatus.FAILED)
        return f"进度: {completed}/{total} 完成, {failed} 失败"