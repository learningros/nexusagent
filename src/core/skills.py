"""
技能框架：Skill 定义、加载、路由和记忆域隔离。

每个技能是一组预配置的行为包，包含：
- 角色提示词（系统提示词）
- 专属工具集
- 记忆域（独立的 MTM topic）
- 输出格式规范
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Optional

from .config import get_config
from .memory import MemoryManager, get_memory_manager
from ..tools.base import BaseTool, ToolRegistry

logger = logging.getLogger(__name__)


@dataclass
class Skill:
    """
    技能定义。

    Attributes:
        name: 技能名称（唯一标识）
        display_name: 显示名称
        description: 技能描述
        system_prompt: 系统提示词
        tools: 专属工具名称列表
        memory_domain: 记忆域名称（MTM topic）
        output_format: 输出格式描述
        reasoning_mode: 推理模式（"react" 或 "plan_execute"）
    """
    name: str
    display_name: str = ""
    description: str = ""
    system_prompt: str = ""
    tools: list[str] = field(default_factory=list)
    memory_domain: str = ""
    output_format: str = ""
    reasoning_mode: str = "react"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "description": self.description,
            "system_prompt": self.system_prompt,
            "tools": self.tools,
            "memory_domain": self.memory_domain,
            "output_format": self.output_format,
            "reasoning_mode": self.reasoning_mode,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Skill":
        return cls(
            name=data["name"],
            display_name=data.get("display_name", data["name"]),
            description=data.get("description", ""),
            system_prompt=data.get("system_prompt", ""),
            tools=data.get("tools", []),
            memory_domain=data.get("memory_domain", data["name"]),
            output_format=data.get("output_format", ""),
            reasoning_mode=data.get("reasoning_mode", "react"),
        )


class SkillLoader:
    """
    技能加载器。

    从 skills/ 目录加载技能定义（JSON 格式）。
    每个技能一个 JSON 文件，如 skills/research.json。
    """

    def __init__(self, skills_dir: Optional[str] = None):
        self._dir = skills_dir or get_config().skills_dir
        self._skills: dict[str, Skill] = {}

    def load_all(self) -> dict[str, Skill]:
        """加载目录下所有技能"""
        if not os.path.exists(self._dir):
            logger.info("技能目录不存在: %s", self._dir)
            return {}

        for filename in os.listdir(self._dir):
            if filename.endswith(".json"):
                filepath = os.path.join(self._dir, filename)
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    skill = Skill.from_dict(data)
                    self._skills[skill.name] = skill
                    logger.info("加载技能: %s (%s)", skill.name, skill.display_name)
                except (json.JSONDecodeError, KeyError) as e:
                    logger.warning("技能文件加载失败: %s - %s", filename, e)

        return self._skills

    def get(self, name: str) -> Optional[Skill]:
        """获取指定技能"""
        return self._skills.get(name)

    def list_skills(self) -> list[Skill]:
        """列出所有已加载技能"""
        return list(self._skills.values())

    def reload(self) -> dict[str, Skill]:
        """重新加载所有技能"""
        self._skills.clear()
        return self.load_all()


class SkillRouter:
    """
    技能路由器。

    根据用户命令或意图选择最匹配的技能。
    支持显式切换（/skill research）和意图自动识别。
    """

    def __init__(self, skills: dict[str, Skill]):
        self._skills = skills
        self._current_skill: Optional[Skill] = None
        self._memory = get_memory_manager()

    def switch(self, skill_name: str) -> bool:
        """
        显式切换到指定技能。

        Args:
            skill_name: 技能名称

        Returns:
            是否切换成功
        """
        skill = self._skills.get(skill_name)
        if skill is None:
            logger.warning("技能 '%s' 不存在，可用技能: %s", skill_name, list(self._skills.keys()))
            return False

        self._current_skill = skill
        logger.info("切换技能: %s (%s)", skill.name, skill.display_name)
        return True

    def auto_detect(self, user_input: str) -> Optional[Skill]:
        """
        根据用户输入自动检测最合适的技能。

        基于关键词匹配（轻量规则），后续可升级为 LLM 分类。
        """
        input_lower = user_input.lower()

        # 关键词映射
        keyword_map = {
            "research": ["调研", "论文", "文献", "研究", "学术", "分析数据", "统计"],
            "daily": ["天气", "翻译", "邮件", "日程", "提醒"],
            "task": ["任务", "待办", "计划", "进度", "看板"],
            "report": ["报告", "PPT", "汇报", "演示", "幻灯片"],
            "code": ["代码", "编程", "Python", "bug", "debug", "脚本"],
        }

        for skill_name, keywords in keyword_map.items():
            if skill_name in self._skills:
                for kw in keywords:
                    if kw in input_lower:
                        return self._skills[skill_name]

        return None

    def get_current(self) -> Optional[Skill]:
        """获取当前激活的技能"""
        return self._current_skill

    def get_memory_context(self) -> str:
        """获取当前技能的记忆上下文"""
        if self._current_skill and self._current_skill.memory_domain:
            return self._memory.get_mtm_context(self._current_skill.memory_domain)
        return ""

    def list_available(self) -> list[dict[str, str]]:
        """列出所有可用技能"""
        return [
            {
                "name": s.name,
                "display_name": s.display_name,
                "description": s.description,
            }
            for s in self._skills.values()
        ]


def build_default_skills() -> dict[str, Skill]:
    """
    构建内置默认技能。

    当 skills/ 目录为空时，使用这些内置技能。
    """
    return {
        "research": Skill(
            name="research",
            display_name="专业科研",
            description="文献检索、数据分析、学术写作",
            system_prompt="""你是一个专业的科研助手。你的工作流程：
1. 使用搜索工具检索相关文献和数据
2. 分析数据，提取关键发现
3. 撰写结构化的学术内容

输出要求：数据准确、引用可追溯、逻辑严谨。""",
            tools=["web_search", "web_fetch", "file_read", "file_write"],
            memory_domain="research_kb",
            output_format="Markdown 格式的结构化报告",
            reasoning_mode="plan_execute",
        ),
        "daily": Skill(
            name="daily",
            display_name="日常使用",
            description="信息查询、翻译、邮件、日程管理",
            system_prompt="""你是一个日常助手，快速响应用户的日常需求。
工作原则：简洁、准确、高效。""",
            tools=["web_search", "file_read", "file_write"],
            memory_domain="daily_ctx",
            output_format="简洁文本",
            reasoning_mode="react",
        ),
        "task": Skill(
            name="task",
            display_name="任务处理",
            description="任务分解、流程自动化、进度跟踪",
            system_prompt="""你是一个项目管理助手。你的工作流程：
1. 将复杂任务拆解为可执行的子任务
2. 跟踪每个子任务的状态
3. 汇总进度报告

输出要求：结构化清单、状态明确、可操作。""",
            tools=["file_read", "file_write"],
            memory_domain="task_state",
            output_format="任务清单 / 看板视图",
            reasoning_mode="plan_execute",
        ),
        "report": Skill(
            name="report",
            display_name="汇报制作",
            description="PPT 生成、数据可视化、报告撰写",
            system_prompt="""你是一个汇报专家。你的工作流程：
1. 理解汇报的目标受众和场景
2. 将信息转化为视觉友好的演示内容
3. 确保叙事逻辑清晰

输出要求：结构完整、视觉友好、叙事清晰。""",
            tools=["file_read", "file_write"],
            memory_domain="report_templates",
            output_format="Markdown / 结构化报告",
            reasoning_mode="plan_execute",
        ),
    }


# 全局技能路由单例
_skill_router: Optional[SkillRouter] = None


def get_skill_router() -> SkillRouter:
    """获取全局技能路由器（延迟初始化）"""
    global _skill_router
    if _skill_router is None:
        loader = SkillLoader()
        skills = loader.load_all()
        if not skills:
            skills = build_default_skills()
            logger.info("使用内置默认技能 (%d 个)", len(skills))
        _skill_router = SkillRouter(skills)
    return _skill_router


def reset_skill_router() -> None:
    """重置全局单例（用于测试或清除状态）"""
    global _skill_router
    _skill_router = None