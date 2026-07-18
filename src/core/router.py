"""
智能路由层（Router）：分析用户意图，决定使用哪种执行范式。

简单任务 → ReAct（快速响应）
复杂任务 → Plan-and-Execute（多步规划）
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage

from .config import get_config
from .llm import LLMManager, get_llm_manager

logger = logging.getLogger(__name__)


class ExecutionMode(str, Enum):
    """执行模式"""
    REACT = "react"
    PLAN_EXECUTE = "plan_execute"


@dataclass
class RouteResult:
    """路由决策结果"""
    mode: ExecutionMode
    confidence: float
    reason: str


# 路由器系统提示词
ROUTER_SYSTEM_PROMPT = """你是一个任务复杂度分类器。分析用户的输入，判断应该用哪种方式处理。

## 分类标准

**简单任务 → "react"**
- 单一问题，一步即可回答
- 简单的文件操作（读一个文件、写一段文字）
- 不需要多步推理或信息收集
- 例如："今天天气怎么样"、"帮我翻译一句话"、"1+1等于几"

**复杂任务 → "plan_execute"**
- 需要多步操作才能完成
- 需要搜索信息后整理/分析/创作
- 涉及多个工具或多个子任务的协调
- 例如："调研2026年AI Agent框架格局并写报告"、"分析这份数据并生成可视化"

## 输出格式
严格按以下 JSON 输出：
```json
{
  "mode": "react" 或 "plan_execute",
  "confidence": 0.0 到 1.0 的置信度,
  "reason": "简短的判断理由"
}
```"""


class Router:
    """
    智能路由器。

    分析用户输入的复杂度和类型，自动选择最合适的执行范式。
    """

    def __init__(self, llm_manager: Optional[LLMManager] = None):
        self._llm = llm_manager or get_llm_manager()
        self._config = get_config()
        self._last_route: Optional[RouteResult] = None

    def route(self, user_input: str) -> RouteResult:
        """
        分析用户输入并决定执行模式。

        Args:
            user_input: 用户输入

        Returns:
            RouteResult 路由决策
        """
        # 先尝试规则快速匹配（避免不必要的 LLM 调用）
        rule_result = self._rule_based_route(user_input)
        if rule_result is not None:
            self._last_route = rule_result
            logger.info("规则路由: mode=%s, reason=%s", rule_result.mode.value, rule_result.reason)
            return rule_result

        # 调用 LLM 进行意图分类
        logger.info("LLM 路由分析: %s", user_input[:80])
        result = self._llm_route(user_input)
        self._last_route = result
        return result

    def _rule_based_route(self, user_input: str) -> Optional[RouteResult]:
        """
        基于规则的快速路由。

        对明显的简单查询直接返回结果，避免 LLM 调用的延迟和成本。
        """
        input_lower = user_input.lower().strip()

        # 显式命令（简单）
        simple_patterns = [
            "/tools", "/clear", "/quit", "/help",
        ]
        for pattern in simple_patterns:
            if input_lower == pattern:
                return RouteResult(
                    mode=ExecutionMode.REACT,
                    confidence=1.0,
                    reason="显式命令",
                )

        # 显式规划命令
        if input_lower.startswith("/plan "):
            return RouteResult(
                mode=ExecutionMode.PLAN_EXECUTE,
                confidence=1.0,
                reason="显式规划命令",
            )

        # 极短输入（通常是简单查询）
        if len(input_lower) <= 15 and not any(
            kw in input_lower for kw in ["调研", "报告", "分析", "写一篇", "帮我做"]
        ):
            return RouteResult(
                mode=ExecutionMode.REACT,
                confidence=0.85,
                reason="短输入，可能为简单查询",
            )

        # 包含复杂任务关键词
        complex_keywords = [
            "调研", "报告", "分析", "并写", "并生成", "写一篇",
            "做一份", "对比分析", "竞品", "综述", "方案",
        ]
        for kw in complex_keywords:
            if kw in input_lower:
                return RouteResult(
                    mode=ExecutionMode.PLAN_EXECUTE,
                    confidence=0.9,
                    reason=f"检测到复杂任务关键词: {kw}",
                )

        # 无法通过规则判断，交给 LLM
        return None

    def _llm_route(self, user_input: str) -> RouteResult:
        """调用 LLM 进行意图分类"""
        messages = [
            SystemMessage(content=ROUTER_SYSTEM_PROMPT),
            HumanMessage(content=f"请分类以下用户输入：\n\n{user_input}"),
        ]

        llm_config = self._config.get_executor_llm()  # 用执行模型即可，节约成本
        llm = self._llm._get_or_create(llm_config)

        try:
            response = llm.invoke(messages)
            text = response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            logger.error("LLM 路由失败，回退到 ReAct: %s", e)
            return RouteResult(
                mode=ExecutionMode.REACT,
                confidence=0.5,
                reason=f"路由 LLM 调用失败，回退到 ReAct: {e}",
            )

        # 解析 JSON
        return self._parse_route_response(text)

    def _parse_route_response(self, text: str) -> RouteResult:
        """解析 LLM 的路由响应"""
        json_str = text.strip()
        if "```json" in json_str:
            json_str = json_str.split("```json")[1].split("```")[0].strip()
        elif "```" in json_str:
            json_str = json_str.split("```")[1].split("```")[0].strip()

        try:
            data = json.loads(json_str)
            mode = ExecutionMode.REACT
            if data.get("mode") == "plan_execute":
                mode = ExecutionMode.PLAN_EXECUTE

            return RouteResult(
                mode=mode,
                confidence=float(data.get("confidence", 0.5)),
                reason=data.get("reason", ""),
            )
        except (json.JSONDecodeError, ValueError, TypeError) as e:
            logger.warning("路由响应解析失败，回退到 ReAct: %s", e)
            return RouteResult(
                mode=ExecutionMode.REACT,
                confidence=0.3,
                reason="路由响应解析失败",
            )