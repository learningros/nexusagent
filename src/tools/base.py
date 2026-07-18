"""
NexusAgent 工具基类与注册机制。

所有工具都继承 BaseTool，通过 ToolRegistry 统一管理注册和调用。
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from typing import Any, Optional

logger = logging.getLogger(__name__)


class BaseTool(ABC):
    """
    工具基类。

    每个工具需要定义 name、description 和 parameters，
    并实现 execute() 方法处理实际逻辑。
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """工具名称，Agent 通过此名称调用工具"""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """工具描述，LLM 根据此描述决定何时使用该工具"""
        ...

    @property
    @abstractmethod
    def parameters(self) -> dict[str, Any]:
        """
        工具参数的 JSON Schema 定义。

        Returns:
            符合 OpenAI Function Calling 格式的参数定义
        """
        ...

    @abstractmethod
    def execute(self, **kwargs) -> str:
        """
        执行工具逻辑。

        Args:
            **kwargs: 工具参数

        Returns:
            工具执行结果的文本描述
        """
        ...

    def to_openai_tool(self) -> dict[str, Any]:
        """
        转换为 OpenAI Function Calling 格式的工具定义。
        用于传递给支持 Function Calling 的 LLM。
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            }
        }

    def __repr__(self) -> str:
        return f"<Tool: {self.name}>"


class ToolRegistry:
    """
    工具注册中心。

    管理所有可用工具的注册、查找和调用。
    """

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """注册一个工具"""
        if tool.name in self._tools:
            logger.warning("工具 '%s' 已存在，将被覆盖", tool.name)
        self._tools[tool.name] = tool
        logger.info("注册工具: %s", tool.name)

    def get(self, name: str) -> Optional[BaseTool]:
        """根据名称获取工具"""
        return self._tools.get(name)

    def call(self, name: str, **kwargs) -> str:
        """
        调用指定工具。

        Args:
            name: 工具名称
            **kwargs: 工具参数

        Returns:
            工具执行结果

        Raises:
            ValueError: 工具不存在
        """
        tool = self.get(name)
        if tool is None:
            raise ValueError(f"工具 '{name}' 未注册。可用工具: {list(self._tools.keys())}")

        logger.info("调用工具: %s, 参数: %s", name, json.dumps(kwargs, ensure_ascii=False))
        try:
            result = tool.execute(**kwargs)
            logger.info("工具 '%s' 执行成功, 结果长度: %d", name, len(result))
            return result
        except Exception as e:
            logger.error("工具 '%s' 执行失败: %s", name, str(e))
            return f"工具执行失败: {type(e).__name__}: {str(e)}"

    def list_tools(self) -> list[str]:
        """列出所有已注册工具的名称"""
        return list(self._tools.keys())

    def get_openai_tools(self) -> list[dict[str, Any]]:
        """获取所有工具的 OpenAI Function Calling 格式定义"""
        return [tool.to_openai_tool() for tool in self._tools.values()]

    def get_tools_description(self) -> str:
        """获取所有工具的描述文本（用于构建提示词）"""
        lines = []
        for tool in self._tools.values():
            lines.append(f"- {tool.name}: {tool.description}")
            params = tool.parameters.get("properties", {})
            if params:
                param_str = ", ".join(params.keys())
                lines.append(f"  参数: {param_str}")
        return "\n".join(lines)


# 全局工具注册单例
_registry: Optional[ToolRegistry] = None


def get_tool_registry() -> ToolRegistry:
    """获取全局工具注册单例"""
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
    return _registry