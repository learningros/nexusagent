"""
ReAct 输出解析模块。

从 LLM 回复中提取 Thought、Action、Action Input 结构化信息。
支持两种模式：
1. Function Calling 模式：LLM 直接返回结构化的工具调用
2. 文本解析模式：从 LLM 文本回复中用正则提取 ReAct 格式
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ReAct 文本格式的正则表达式
THOUGHT_PATTERN = re.compile(r"Thought:\s*(.+?)(?=\n(?:Action|Observation|Final Answer):|$)", re.DOTALL)
ACTION_PATTERN = re.compile(r"Action:\s*(\w+)")
ACTION_INPUT_PATTERN = re.compile(r"Action Input:\s*(.+?)(?=\n(?:Thought|Action|Observation|Final Answer):|$)", re.DOTALL)
FINAL_ANSWER_PATTERN = re.compile(r"Final Answer:\s*(.+?)$", re.DOTALL)


@dataclass
class ParsedAction:
    """解析后的结构化动作"""
    action_name: str
    action_input: dict[str, Any]


@dataclass
class ReActOutput:
    """
    解析后的 ReAct 输出。

    Attributes:
        thought: 推理过程
        action: 解析出的工具调用（如果 LLM 决定调用工具）
        final_answer: 最终答案（如果 LLM 决定直接回复）
        is_final: 是否为最终答案（不再调用工具）
        raw: LLM 原始回复
    """
    thought: str = ""
    action: Optional[ParsedAction] = None
    final_answer: str = ""
    is_final: bool = False
    raw: str = ""


def parse_react_text(text: str) -> ReActOutput:
    """
    从 LLM 文本回复中解析 ReAct 格式。

    支持 "Thought: ... Action: ... Action Input: ..." 和 "Final Answer: ..." 两种格式。

    Args:
        text: LLM 的文本回复

    Returns:
        ReActOutput 结构化结果
    """
    result = ReActOutput(raw=text)

    # 尝试匹配 Final Answer
    final_match = FINAL_ANSWER_PATTERN.search(text)
    if final_match:
        result.is_final = True
        result.final_answer = final_match.group(1).strip()
        # 同时提取 Final Answer 前的 Thought
        thought_match = THOUGHT_PATTERN.search(text[:final_match.start()])
        if thought_match:
            result.thought = thought_match.group(1).strip()
        return result

    # 尝试匹配 Thought
    thought_match = THOUGHT_PATTERN.search(text)
    if thought_match:
        result.thought = thought_match.group(1).strip()

    # 尝试匹配 Action
    action_match = ACTION_PATTERN.search(text)
    if action_match:
        action_name = action_match.group(1).strip()

        # 尝试匹配 Action Input
        input_match = ACTION_INPUT_PATTERN.search(text)
        action_input = {}
        if input_match:
            raw_input = input_match.group(1).strip()
            # 尝试解析为 JSON
            try:
                action_input = json.loads(raw_input)
            except json.JSONDecodeError:
                # 如果不是 JSON，作为单个参数传入
                action_input = {"input": raw_input}

        result.action = ParsedAction(action_name=action_name, action_input=action_input)

    return result


def parse_function_call(tool_calls: list[dict]) -> ReActOutput:
    """
    从 LLM 的 Function Calling 响应中解析工具调用。

    Args:
        tool_calls: OpenAI 格式的 tool_calls 列表

    Returns:
        ReActOutput 结构化结果
    """
    result = ReActOutput(raw=str(tool_calls))

    if not tool_calls:
        result.is_final = True
        return result

    # 取第一个工具调用（ReAct 模式下每次只调用一个工具）
    call = tool_calls[0]
    function = call.get("function", {})
    action_name = function.get("name", "")

    # 解析参数
    try:
        action_input = json.loads(function.get("arguments", "{}"))
    except (json.JSONDecodeError, TypeError):
        action_input = {}

    result.action = ParsedAction(action_name=action_name, action_input=action_input)
    return result


def parse_llm_response(response: Any) -> ReActOutput:
    """
    统一解析 LLM 响应。

    自动判断响应格式（Function Calling 或纯文本）并选择对应的解析方式。

    Args:
        response: LangChain 的 AIMessage 对象

    Returns:
        ReActOutput 结构化结果
    """
    # 检查是否有 Function Calling 响应
    if hasattr(response, "tool_calls") and response.tool_calls:
        logger.debug("检测到 Function Calling 响应, tool_calls=%d", len(response.tool_calls))
        return parse_function_call(response.tool_calls)

    # 回退到文本解析
    text = response.content if hasattr(response, "content") else str(response)
    return parse_react_text(text)