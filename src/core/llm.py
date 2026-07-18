"""
NexusAgent LLM 封装模块。

提供统一的 llm_call() 接口，屏蔽不同 LLM 提供商的差异。
支持 DeepSeek、通义千问、硅基流动等 OpenAI 兼容格式的模型。
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from langchain_openai import ChatOpenAI

from .config import AgentConfig, LLMConfig, get_config

logger = logging.getLogger(__name__)


class LLMManager:
    """
    LLM 管理器：管理多个 LLM 实例，提供统一的调用接口。

    所有接入的模型均兼容 OpenAI API 格式（通过 base_url 指定端点）。
    """

    def __init__(self, config: Optional[AgentConfig] = None):
        self._config = config or get_config()
        self._instances: dict[str, ChatOpenAI] = {}
        logger.info("LLMManager 初始化完成")

    def _get_or_create(self, llm_config: LLMConfig) -> ChatOpenAI:
        """
        获取或创建 ChatOpenAI 实例。
        相同的 (api_key, base_url, model) 组合会复用同一实例。
        """
        cache_key = f"{llm_config.base_url}|{llm_config.model}"
        if cache_key not in self._instances:
            if not llm_config.api_key:
                raise ValueError(f"LLM '{llm_config.model}' 的 API Key 未配置")
            self._instances[cache_key] = ChatOpenAI(
                api_key=llm_config.api_key,
                base_url=llm_config.base_url,
                model=llm_config.model,
                temperature=0.7,
                max_tokens=4096,
            )
            logger.info("创建 LLM 实例: model=%s, base_url=%s", llm_config.model, llm_config.base_url)
        return self._instances[cache_key]

    def call(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: Optional[float] = None,
        model_role: str = "default",
    ) -> str:
        """
        调用 LLM 并返回文本回复。

        Args:
            prompt: 用户提示词
            system_prompt: 系统提示词（可选）
            temperature: 覆盖默认温度（可选）
            model_role: 模型角色，"default" 使用默认模型

        Returns:
            LLM 的文本回复
        """
        llm_config = self._config.get_default_llm()
        llm = self._get_or_create(llm_config)

        # 构建消息列表
        messages = []
        if system_prompt:
            messages.append(("system", system_prompt))
        messages.append(("human", prompt))

        logger.debug("LLM 调用: model=%s, prompt_len=%d", llm_config.model, len(prompt))

        # 调用并获取文本回复
        kwargs = {}
        if temperature is not None:
            kwargs["temperature"] = temperature

        response = llm.invoke(messages, **kwargs)
        result = response.content if hasattr(response, "content") else str(response)

        logger.debug("LLM 回复: len=%d", len(result))
        return result

    def call_with_messages(
        self,
        messages: list,
        temperature: Optional[float] = None,
    ) -> str:
        """
        使用 LangChain Message 格式调用 LLM。

        Args:
            messages: 消息列表，如 [SystemMessage(...), HumanMessage(...)]
            temperature: 覆盖默认温度

        Returns:
            LLM 的文本回复
        """
        llm_config = self._config.get_default_llm()
        llm = self._get_or_create(llm_config)

        kwargs = {}
        if temperature is not None:
            kwargs["temperature"] = temperature

        response = llm.invoke(messages, **kwargs)
        return response.content if hasattr(response, "content") else str(response)

    def bind_tools(self, tools: list[dict]) -> Any:
        """
        为默认 LLM 绑定工具定义（Function Calling）。

        Args:
            tools: OpenAI 格式的工具定义列表

        Returns:
            绑定工具后的 LLM 实例
        """
        llm_config = self._config.get_default_llm()
        llm = self._get_or_create(llm_config)
        return llm.bind_tools(tools)


# 全局 LLM 管理器单例
_llm_manager: Optional[LLMManager] = None


def get_llm_manager() -> LLMManager:
    """获取全局 LLM 管理器单例"""
    global _llm_manager
    if _llm_manager is None:
        _llm_manager = LLMManager()
    return _llm_manager


def llm_call(prompt: str, system_prompt: str = "", **kwargs) -> str:
    """
    便捷函数：调用默认 LLM 并返回文本回复。

    Args:
        prompt: 用户提示词
        system_prompt: 系统提示词
        **kwargs: 传递给 LLMManager.call() 的额外参数

    Returns:
        LLM 的文本回复
    """
    return get_llm_manager().call(prompt, system_prompt=system_prompt, **kwargs)