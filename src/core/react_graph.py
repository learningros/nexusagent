"""
NexusAgent ReAct 图构建模块。

基于 LangGraph 构建 INIT → THINK → ACT → OBSERVE 的 ReAct 推理循环。
支持 Function Calling 和文本解析两种模式。
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from .config import get_config
from .llm import get_llm_manager, LLMManager
from .parser import parse_llm_response, ReActOutput
from .state import AgentState
from ..tools.base import ToolRegistry, get_tool_registry

logger = logging.getLogger(__name__)

# ReAct 系统提示词
SYSTEM_PROMPT = """你是一个智能助手 NexusAgent。你可以使用工具来帮助用户完成任务。

可用工具：
{tools_description}

请按以下格式思考和行动：

Thought: 分析用户的需求，思考下一步该怎么做
Action: 选择一个工具名称
Action Input: 工具的参数（JSON 格式）

当你获得足够的信息可以回答用户时，使用以下格式：
Thought: 总结你的发现
Final Answer: 你的最终回复

重要规则：
1. 每次只能调用一个工具
2. 工具参数必须是有效的 JSON 格式
3. 如果工具调用失败，尝试换一种方式
4. 如果不需要工具就能回答，直接给出 Final Answer"""


class ReActGraph:
    """
    ReAct 推理循环引擎。

    基于函数式调用构建 LangGraph 状态机，
    实现 Thought → Action → Observation 的迭代循环。
    """

    def __init__(
        self,
        llm_manager: Optional[LLMManager] = None,
        tool_registry: Optional[ToolRegistry] = None,
        max_rounds: Optional[int] = None,
    ):
        self._llm = llm_manager or get_llm_manager()
        self._tools = tool_registry or get_tool_registry()
        self._config = get_config()
        self._max_rounds = max_rounds or self._config.max_react_rounds
        self._trace_logs: list[dict] = []

    def _build_system_prompt(self) -> str:
        """构建包含当前可用工具描述的系统提示词"""
        tools_desc = self._tools.get_tools_description()
        if not tools_desc:
            tools_desc = "（无可用工具）"
        return SYSTEM_PROMPT.format(tools_description=tools_desc)

    def _think(self, state: AgentState) -> AgentState:
        """
        THINK 节点：将当前状态发送给 LLM，获取下一步决策。

        LLM 会根据对话历史和可用工具，决定是调用工具还是给出最终答案。
        """
        logger.info("=== THINK (Round %d) ===", state.round_count + 1)

        # 构建消息列表
        messages = [SystemMessage(content=self._build_system_prompt())]

        # 添加历史消息
        for msg in state.messages:
            messages.append(msg)

        # 如果有上一步的 Observation，追加到对话中
        if state.observation:
            messages.append(HumanMessage(
                content=f"Observation: {state.observation}\n\n请继续思考和行动。"
            ))

        # 调用 LLM（优先使用 Function Calling 模式）
        openai_tools = self._tools.get_openai_tools()
        llm = self._llm._get_or_create(self._config.get_default_llm())

        if openai_tools:
            # Function Calling 模式
            llm_with_tools = llm.bind_tools(openai_tools)
            response = llm_with_tools.invoke(messages)
        else:
            # 纯文本模式
            response = llm.invoke(messages)

        # 解析响应
        parsed = parse_llm_response(response)

        # 更新状态
        state.thought = parsed.thought
        state.messages.append(response)

        if parsed.is_final:
            state.final_answer = parsed.final_answer
            state.is_finished = True
            logger.info("THINK → Final Answer: %s", parsed.final_answer[:100])
        elif parsed.action:
            state.action = parsed.action.action_name
            state.action_input = json.dumps(parsed.action.action_input, ensure_ascii=False)
            logger.info("THINK → Action: %s, Input: %s", state.action, state.action_input[:100])
        else:
            # LLM 没有给出明确指令，视为最终答案
            text = response.content if hasattr(response, "content") else str(response)
            state.final_answer = text
            state.is_finished = True
            logger.info("THINK → 未识别格式，作为最终答案: %s", text[:100])

        return state

    def _act(self, state: AgentState) -> AgentState:
        """
        ACT 节点：执行 LLM 决定的工具调用。
        """
        if state.is_finished or not state.action:
            logger.info("ACT → 跳过（已结束或无动作）")
            return state

        logger.info("=== ACT: %s ===", state.action)

        # 解析工具参数
        try:
            action_input = json.loads(state.action_input)
        except json.JSONDecodeError:
            action_input = {"input": state.action_input}

        # 调用工具
        observation = self._tools.call(state.action, **action_input)
        state.observation = observation

        logger.info("ACT → Observation: %s", observation[:200])
        return state

    def _check_should_continue(self, state: AgentState) -> str:
        """
        条件边：判断是否继续循环。

        Returns:
            "continue" 继续循环
            "end" 结束循环
        """
        if state.is_finished:
            return "end"

        if state.round_count >= self._max_rounds:
            state.final_answer = f"已达到最大推理轮次（{self._max_rounds} 轮），无法继续。当前进度：{state.thought}"
            state.is_finished = True
            logger.warning("达到最大轮次限制: %d", self._max_rounds)
            return "end"

        if not state.action:
            return "end"

        return "continue"

    def run(self, user_input: str) -> str:
        """
        执行完整的 ReAct 循环。

        Args:
            user_input: 用户输入

        Returns:
            Agent 的最终回复
        """
        start_time = time.time()

        # 初始化状态
        state = AgentState(
            messages=[HumanMessage(content=user_input)],
            user_input=user_input,
        )

        logger.info("=" * 60)
        logger.info("NexusAgent 启动: %s", user_input[:100])
        logger.info("可用工具: %s", self._tools.list_tools())
        logger.info("=" * 60)

        # ReAct 主循环
        while not state.is_finished:
            # THINK: LLM 决策
            state = self._think(state)

            # 检查是否结束
            if self._check_should_continue(state) == "end":
                break

            # ACT: 执行工具
            state = self._act(state)

            # 记录追踪日志
            self._trace_logs.append(state.to_trace_log())

            # 递增轮次
            state.round_count += 1

        elapsed = time.time() - start_time
        logger.info("=" * 60)
        logger.info("NexusAgent 完成: %d 轮, %.2f 秒", state.round_count, elapsed)
        logger.info("最终回复: %s", state.final_answer[:200])
        logger.info("=" * 60)

        return state.final_answer

    def get_trace_logs(self) -> list[dict]:
        """获取本次运行的追踪日志"""
        return self._trace_logs