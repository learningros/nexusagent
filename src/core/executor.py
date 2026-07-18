"""
执行器（Executor）：逐步执行计划中的每个步骤。

支持为不同 Agent 分配不同工具集，支持单步和并行执行。
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage

from .config import get_config
from .llm import LLMManager, get_llm_manager
from .plan import ExecutionPlan, PlanStep, StepStatus
from .react_graph import ReActGraph
from ..tools.base import ToolRegistry

logger = logging.getLogger(__name__)

# 各 Agent 角色的系统提示词
AGENT_PROMPTS = {
    "search": """你是一个专业的搜索调研 Agent。你的任务是检索信息、阅读网页、收集数据。

你可以使用以下工具：
- web_search: 搜索互联网
- web_fetch: 抓取网页全文
- file_read: 读取本地文件

工作流程：
1. 理解你的搜索目标
2. 使用 web_search 搜索相关信息
3. 对有价值的搜索结果使用 web_fetch 获取详细内容
4. 整理和总结你找到的信息

输出要求：信息要准确、结构化、有来源。不要编造信息。""",

    "writer": """你是一个专业的内容创作 Agent。你的任务是根据提供的信息撰写内容。

你可以使用以下工具：
- file_write: 将内容写入文件
- file_read: 读取参考文件

工作原则：
1. 严格基于提供的上下文和信息撰写，不要编造
2. 内容结构清晰，逻辑连贯
3. 使用 Markdown 格式
4. 适当引用数据来源

输出要求：内容完整、准确、可读性强。""",

    "default": "",
}


class Executor:
    """
    计划执行器。

    接收执行计划，逐步调用对应的 Agent 执行每个步骤。
    支持将步骤结果传递给后续步骤。
    """

    def __init__(
        self,
        llm_manager: Optional[LLMManager] = None,
        tool_registry: Optional[ToolRegistry] = None,
    ):
        self._llm = llm_manager or get_llm_manager()
        self._config = get_config()
        self._tools = tool_registry or ToolRegistry()
        self._agent_cache: dict[str, ReActGraph] = {}

    def _get_agent(self, agent_name: str) -> ReActGraph:
        """
        获取或创建指定角色的 ReActGraph 实例。

        不同 Agent 共享工具注册中心，但各自维护独立的对话历史。
        """
        if agent_name not in self._agent_cache:
            self._agent_cache[agent_name] = ReActGraph(
                llm_manager=self._llm,
                tool_registry=self._tools,
            )
            logger.info("创建 Agent 实例: %s", agent_name)
        return self._agent_cache[agent_name]

    def execute_step(self, step: PlanStep, context: str = "") -> str:
        """
        执行单个计划步骤。

        Args:
            step: 要执行的步骤
            context: 前置步骤的结果上下文

        Returns:
            步骤执行结果
        """
        logger.info("执行步骤 %s [%s]: %s", step.step_id, step.agent, step.description[:80])

        # 构建执行提示词
        prompt = self._build_step_prompt(step, context)

        # 使用执行模型（优先 Qwen3-Turbo）获取快速响应
        agent = self._get_agent(step.agent)

        start_time = time.time()
        try:
            result = agent.run(prompt)
            elapsed = time.time() - start_time

            step.status = StepStatus.COMPLETED
            step.result = result
            logger.info("步骤 %s 完成 (%.2fs): %s", step.step_id, elapsed, result[:100])
            return result

        except Exception as e:
            step.status = StepStatus.FAILED
            step.error = str(e)
            logger.error("步骤 %s 失败: %s", step.step_id, e)
            return f"步骤执行失败: {e}"

    def _build_step_prompt(self, step: PlanStep, context: str) -> str:
        """构建步骤执行的完整提示词"""
        parts = []

        # Agent 角色提示
        agent_prompt = AGENT_PROMPTS.get(step.agent, AGENT_PROMPTS["default"])
        if agent_prompt:
            parts.append(agent_prompt)

        # 前置步骤的结果
        if context:
            parts.append(f"\n## 前置步骤的结果\n{context}")

        # 当前步骤的指令
        parts.append(f"\n## 你当前的任务\n{step.description}")

        if step.expected_output:
            parts.append(f"\n## 期望输出\n{step.expected_output}")

        return "\n".join(parts)

    def execute_plan(self, plan: ExecutionPlan) -> str:
        """
        顺序执行完整计划。

        按依赖关系依次执行每个步骤，将前置步骤的结果传递给后续步骤。

        Args:
            plan: 执行计划

        Returns:
            所有步骤的汇总结果
        """
        logger.info("开始执行计划: %d 个步骤", len(plan.steps))

        results: list[str] = []
        context_parts: dict[str, str] = {}

        for step in plan.steps:
            # 收集依赖步骤的结果作为上下文
            context = ""
            if step.dependencies:
                deps = [context_parts.get(dep, "") for dep in step.dependencies]
                context = "\n\n".join(d for d in deps if d)

            # 执行步骤
            result = self.execute_step(step, context=context)
            context_parts[step.step_id] = f"步骤 {step.step_id} 的结果：\n{result}"
            results.append(f"### 步骤 {step.step_id}: {step.description}\n{result}")

        logger.info("计划执行完成: %s", plan.get_progress())
        return "\n\n".join(results)