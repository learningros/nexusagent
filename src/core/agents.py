"""
专业子 Agent 基类与内置 Agent 实现。

定义 Agent 的角色（Profile）、工具集（Tools）和提示词（Prompt），
SearchAgent 负责信息检索，WriterAgent 负责内容创作。
"""

from __future__ import annotations

import logging
from typing import Optional

from .react_graph import ReActGraph
from ..tools.base import BaseTool, ToolRegistry

logger = logging.getLogger(__name__)


class SubAgent:
    """
    专业子 Agent 基类。

    每个 SubAgent 封装了：
    - name: Agent 标识
    - role: 角色描述（用于 Planner 分配任务）
    - system_prompt: 专属系统提示词
    - tools: 专属工具集
    - _graph: 内部的 ReActGraph 实例
    """

    def __init__(
        self,
        name: str,
        role: str,
        system_prompt: str,
        tools: Optional[list[BaseTool]] = None,
    ):
        self.name = name
        self.role = role
        self.system_prompt = system_prompt

        # 构建专属工具注册中心
        self._tool_registry = ToolRegistry()
        if tools:
            for tool in tools:
                self._tool_registry.register(tool)

        # ReActGraph 在首次调用时延迟创建
        self._graph: Optional[ReActGraph] = None

    def execute(self, task: str, context: str = "") -> str:
        """
        执行任务。

        Args:
            task: 任务描述
            context: 前置步骤的上下文

        Returns:
            执行结果
        """
        prompt = self._build_prompt(task, context)
        return self._get_graph().run(prompt)

    def chat(self, message: str, history: list = None) -> str:
        """
        对话模式执行（保持历史上下文）。

        Args:
            message: 用户消息
            history: 对话历史（LangChain Message 格式）

        Returns:
            回复
        """
        graph = self._get_graph()
        if history:
            graph._trace_logs = history
        return graph.run(message)

    def _build_prompt(self, task: str, context: str) -> str:
        """构建完整的执行提示词"""
        parts = [self.system_prompt]
        if context:
            parts.append(f"\n## 参考信息\n{context}")
        parts.append(f"\n## 任务\n{task}")
        return "\n".join(parts)

    def _get_graph(self) -> ReActGraph:
        """延迟创建 ReActGraph"""
        if self._graph is None:
            from .llm import get_llm_manager
            self._graph = ReActGraph(
                llm_manager=get_llm_manager(),
                tool_registry=self._tool_registry,
            )
            logger.info("SubAgent '%s' 图实例已创建", self.name)
        return self._graph

    def get_tool_names(self) -> list[str]:
        """获取此 Agent 可用的工具列表"""
        return self._tool_registry.list_tools()


class SearchAgent(SubAgent):
    """
    搜索调研 Agent。

    专注于信息检索、网页阅读、数据收集。
    """

    def __init__(self):
        from ..tools.web_tools import WebSearchTool, WebFetchTool
        from ..tools.file_tools import FileReadTool

        super().__init__(
            name="search",
            role="搜索调研 Agent，负责信息检索、网页阅读、数据收集",
            system_prompt="""你是一个专业的搜索调研 Agent。

## 工作原则
1. 使用 web_search 搜索相关信息
2. 对有价值的搜索结果使用 web_fetch 获取详细内容
3. 信息要准确、有来源、结构化
4. 不要编造信息，没有搜到就如实说

## 输出格式
使用 Markdown 格式，包含：
- 关键发现（要点列表）
- 数据支撑（具体数字和来源）
- 信息来源链接""",
            tools=[WebSearchTool(), WebFetchTool(), FileReadTool()],
        )


class WriterAgent(SubAgent):
    """
    内容创作 Agent。

    专注于文章撰写、内容整理、格式化输出。
    """

    def __init__(self):
        from ..tools.file_tools import FileWriteTool, FileReadTool

        super().__init__(
            name="writer",
            role="内容创作 Agent，负责文章撰写、内容整理、格式化输出",
            system_prompt="""你是一个专业的内容创作 Agent。

## 工作原则
1. 严格基于提供的参考信息撰写，不要编造
2. 内容结构清晰，逻辑连贯
3. 使用 Markdown 格式
4. 适当引用数据来源

## 输出格式
- 使用 Markdown 标题层级组织内容
- 段落间逻辑流畅
- 关键观点用加粗强调
- 数据引用标注来源""",
            tools=[FileWriteTool(), FileReadTool()],
        )