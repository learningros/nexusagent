"""
NexusAgent 状态定义。

定义 LangGraph 状态机中流转的统一数据结构，
所有节点通过读写 AgentState 进行通信。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional

from langgraph.graph import add_messages


@dataclass
class AgentState:
    """
    Agent 状态：在 LangGraph 各节点间流转的共享数据。

    Attributes:
        messages: 对话消息列表，兼容 LangChain Message 格式
        user_input: 用户原始输入
        thought: 当前思考步骤的推理内容
        action: 决定调用的工具名称
        action_input: 传递给工具的参数（JSON 字符串）
        observation: 工具执行返回的结果
        final_answer: Agent 的最终回复
        round_count: 当前 ReAct 循环已执行的轮次数
        is_finished: 是否已结束（到达最终答案或超过最大轮次）
    """
    # LangChain 消息格式（用于 LLM 交互）
    messages: list = field(default_factory=list)
    # 用户原始输入
    user_input: str = ""
    # ReAct 循环字段
    thought: str = ""
    action: str = ""
    action_input: str = ""
    observation: str = ""
    # 最终输出
    final_answer: str = ""
    # 控制字段
    round_count: int = 0
    is_finished: bool = False

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典，供 LangGraph 使用"""
        return {
            "messages": self.messages,
            "user_input": self.user_input,
            "thought": self.thought,
            "action": self.action,
            "action_input": self.action_input,
            "observation": self.observation,
            "final_answer": self.final_answer,
            "round_count": self.round_count,
            "is_finished": self.is_finished,
        }

    def to_trace_log(self) -> dict[str, Any]:
        """生成当前步骤的追踪日志（供结构化日志使用）"""
        return {
            "round": self.round_count,
            "thought": self.thought,
            "action": self.action,
            "action_input": self.action_input,
            "observation": self.observation,
        }