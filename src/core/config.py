"""
NexusAgent 配置管理模块。

通过环境变量和 .env 文件管理所有配置项，
支持多 LLM 提供商的 API Key 和模型参数。
"""

import os
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv

# 加载 .env 文件（如果存在），不覆盖已有环境变量
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"), override=False)


@dataclass
class LLMConfig:
    """单个 LLM 提供商的配置"""
    api_key: str
    base_url: str
    model: str


@dataclass
class AgentConfig:
    """NexusAgent 全局配置"""
    # DeepSeek 主脑模型（规划 + Function Calling）
    deepseek: LLMConfig = field(default_factory=lambda: LLMConfig(
        api_key=os.getenv("DEEPSEEK_API_KEY", ""),
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
    ))

    # 通义千问执行模型（永久免费）
    qwen: LLMConfig = field(default_factory=lambda: LLMConfig(
        api_key=os.getenv("QWEN_API_KEY", ""),
        base_url=os.getenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        model=os.getenv("QWEN_MODEL", "qwen-turbo"),
    ))

    # 硅基流动聚合平台（备选）
    siliconflow: LLMConfig = field(default_factory=lambda: LLMConfig(
        api_key=os.getenv("SILICONFLOW_API_KEY", ""),
        base_url=os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"),
        model="deepseek-ai/DeepSeek-V3",
    ))

    # 日志级别
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # Agent 运行参数
    max_react_rounds: int = field(default_factory=lambda: int(os.getenv("MAX_REACT_ROUNDS", "10")))
    agent_timeout_seconds: int = field(default_factory=lambda: int(os.getenv("AGENT_TIMEOUT_SECONDS", "120")))

    # 记忆系统配置
    stm_max_rounds: int = field(default_factory=lambda: int(os.getenv("STM_MAX_ROUNDS", "5")))
    mtm_storage_path: str = field(default_factory=lambda: os.getenv("MTM_STORAGE_PATH", "data/mtm.json"))
    ltm_storage_path: str = field(default_factory=lambda: os.getenv("LTM_STORAGE_PATH", "data/ltm.json"))

    # 技能框架配置
    skills_dir: str = field(default_factory=lambda: os.getenv("SKILLS_DIR", "skills"))

    # Reflection 配置
    reflection_enabled: bool = field(default_factory=lambda: os.getenv("REFLECTION_ENABLED", "true").lower() == "true")
    reflection_max_iterations: int = field(default_factory=lambda: int(os.getenv("REFLECTION_MAX_ITERATIONS", "3")))
    reflection_quality_threshold: float = field(default_factory=lambda: float(os.getenv("REFLECTION_QUALITY_THRESHOLD", "0.7")))

    # Docker 沙箱配置
    docker_enabled: bool = field(default_factory=lambda: os.getenv("DOCKER_ENABLED", "false").lower() == "true")
    docker_cpu_limit: float = field(default_factory=lambda: float(os.getenv("DOCKER_CPU_LIMIT", "1.0")))
    docker_memory_limit: str = field(default_factory=lambda: os.getenv("DOCKER_MEMORY_LIMIT", "512m"))
    docker_timeout: int = field(default_factory=lambda: int(os.getenv("DOCKER_TIMEOUT", "30")))

    # Human-in-the-Loop 配置
    hitl_auto_approve_up_to: str = field(default_factory=lambda: os.getenv("HITL_AUTO_APPROVE_UP_TO", "MEDIUM"))
    hitl_enabled: bool = field(default_factory=lambda: os.getenv("HITL_ENABLED", "true").lower() == "true")

    # 报告生成配置
    report_output_dir: str = field(default_factory=lambda: os.getenv("REPORT_OUTPUT_DIR", "output"))

    # MCP 配置
    mcp_servers_file: str = field(default_factory=lambda: os.getenv("MCP_SERVERS_FILE", "mcp_servers.json"))
    mcp_enabled: bool = field(default_factory=lambda: os.getenv("MCP_ENABLED", "false").lower() == "true")

    # 技能进化配置
    skill_evolve_enabled: bool = field(default_factory=lambda: os.getenv("SKILL_EVOLVE_ENABLED", "true").lower() == "true")
    skill_analytics_path: str = field(default_factory=lambda: os.getenv("SKILL_ANALYTICS_PATH", "data/skill_analytics.json"))

    def get_default_llm(self) -> LLMConfig:
        """
        获取默认 LLM 配置。
        优先使用 DeepSeek，若 API Key 未配置则回退到硅基流动。
        """
        if self.deepseek.api_key:
            return self.deepseek
        if self.siliconflow.api_key:
            return self.siliconflow
        raise ValueError("未配置任何可用的 LLM API Key，请在 .env 文件中设置 DEEPSEEK_API_KEY 或 SILICONFLOW_API_KEY")

    def get_planner_llm(self) -> LLMConfig:
        """获取规划用 LLM（优先 DeepSeek，Function Calling 最强）"""
        if self.deepseek.api_key:
            return self.deepseek
        if self.qwen.api_key:
            return self.qwen
        if self.siliconflow.api_key:
            return self.siliconflow
        return self.deepseek  # 测试环境无 Key 时返回配置结构

    def get_executor_llm(self) -> LLMConfig:
        """获取执行用 LLM（优先 Qwen3-Turbo，永久免费）"""
        if self.qwen.api_key:
            return self.qwen
        if self.deepseek.api_key:
            return self.deepseek
        if self.siliconflow.api_key:
            return self.siliconflow
        return self.qwen  # 测试环境无 Key 时返回配置结构


# 全局配置单例
_config: Optional[AgentConfig] = None


def get_config() -> AgentConfig:
    """获取全局配置单例"""
    global _config
    if _config is None:
        _config = AgentConfig()
    return _config