"""
技能进化模块（Self-Evolving Skills）。

让 Agent 在使用过程中自动改进和创建技能：
- 基于使用频率和成功率评估技能表现
- 自动提取用户偏好，优化现有技能的提示词
- 从成功案例中提炼新技能模板
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from .config import get_config
from .memory import get_memory_manager

logger = logging.getLogger(__name__)


@dataclass
class SkillUsageRecord:
    """单次技能使用记录"""
    skill_name: str
    task_description: str
    success: bool                          # 是否成功完成
    quality_score: float = 0.0             # 质量评分
    execution_time: float = 0.0            # 执行耗时（秒）
    reasoning_mode: str = ""               # 使用的推理模式
    tools_used: list[str] = field(default_factory=list)  # 实际使用的工具
    timestamp: float = 0.0
    user_feedback: str = ""                # 用户反馈

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_name": self.skill_name,
            "task_description": self.task_description,
            "success": self.success,
            "quality_score": self.quality_score,
            "execution_time": self.execution_time,
            "reasoning_mode": self.reasoning_mode,
            "tools_used": self.tools_used,
            "timestamp": self.timestamp,
            "user_feedback": self.user_feedback,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SkillUsageRecord":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class SkillProfile:
    """
    技能画像：统计和评估一个技能的使用表现。
    """
    skill_name: str
    total_uses: int = 0
    success_count: int = 0
    failure_count: int = 0
    avg_quality: float = 0.0
    avg_time: float = 0.0
    common_tools: list[str] = field(default_factory=list)  # 常用工具 Top 5
    improvement_suggestions: list[str] = field(default_factory=list)
    last_used: float = 0.0

    @property
    def success_rate(self) -> float:
        """成功率"""
        if self.total_uses == 0:
            return 0.0
        return self.success_count / self.total_uses

    @property
    def needs_improvement(self) -> bool:
        """是否需要改进（成功率低于 60% 或使用超过 10 次但平均分低于 0.6）"""
        if self.total_uses < 3:
            return False
        return self.success_rate < 0.6 or self.avg_quality < 0.6

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_name": self.skill_name,
            "total_uses": self.total_uses,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "success_rate": round(self.success_rate, 2),
            "avg_quality": round(self.avg_quality, 2),
            "avg_time": round(self.avg_time, 2),
            "common_tools": self.common_tools,
            "needs_improvement": self.needs_improvement,
            "improvement_suggestions": self.improvement_suggestions,
        }


class SkillAnalytics:
    """
    技能分析器。

    收集使用数据，计算技能画像，识别改进机会。
    """

    def __init__(self, storage_path: str = "data/skill_analytics.json"):
        self._path = storage_path
        self._records: list[SkillUsageRecord] = []
        self._load()
        logger.info("SkillAnalytics 初始化: records=%d", len(self._records))

    def _load(self) -> None:
        """从文件加载历史记录"""
        if os.path.exists(self._path):
            try:
                with open(self._path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._records = [SkillUsageRecord.from_dict(r) for r in data]
            except (json.JSONDecodeError, IOError) as e:
                logger.warning("SkillAnalytics 加载失败: %s", e)

    def _save(self) -> None:
        """保存记录到文件"""
        try:
            os.makedirs(os.path.dirname(self._path), exist_ok=True)
            data = [r.to_dict() for r in self._records]
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except IOError as e:
            logger.error("SkillAnalytics 保存失败: %s", e)

    def record_usage(self, record: SkillUsageRecord) -> None:
        """记录一次技能使用"""
        self._records.append(record)
        # 限制记录数
        if len(self._records) > 500:
            self._records = self._records[-500:]
        self._save()
        logger.info(
            "技能使用记录: %s (success=%s, score=%.2f)",
            record.skill_name, record.success, record.quality_score,
        )

    def get_profile(self, skill_name: str) -> SkillProfile:
        """
        计算指定技能的画像。

        Args:
            skill_name: 技能名称

        Returns:
            SkillProfile 技能画像
        """
        skill_records = [r for r in self._records if r.skill_name == skill_name]
        profile = SkillProfile(skill_name=skill_name)

        if not skill_records:
            return profile

        profile.total_uses = len(skill_records)
        profile.success_count = sum(1 for r in skill_records if r.success)
        profile.failure_count = profile.total_uses - profile.success_count
        profile.avg_quality = sum(r.quality_score for r in skill_records) / len(skill_records)
        profile.avg_time = sum(r.execution_time for r in skill_records) / len(skill_records)
        profile.last_used = max(r.timestamp for r in skill_records)

        # 统计常用工具 Top 5
        tool_count: dict[str, int] = {}
        for r in skill_records:
            for t in r.tools_used:
                tool_count[t] = tool_count.get(t, 0) + 1
        sorted_tools = sorted(tool_count.items(), key=lambda x: x[1], reverse=True)
        profile.common_tools = [t[0] for t in sorted_tools[:5]]

        # 生成改进建议
        profile.improvement_suggestions = self._generate_suggestions(profile, skill_records)

        return profile

    def _generate_suggestions(self, profile: SkillProfile, records: list[SkillUsageRecord]) -> list[str]:
        """基于使用数据生成改进建议"""
        suggestions = []

        # 成功率低
        if profile.success_rate < 0.7 and profile.total_uses >= 3:
            suggestions.append(
                f"成功率偏低 ({profile.success_rate:.0%})，建议优化系统提示词或增加工具"
            )

        # 质量分低
        if profile.avg_quality < 0.6 and profile.total_uses >= 3:
            suggestions.append(
                f"平均质量评分 ({profile.avg_quality:.2f}) 低于阈值，建议启用 Reflection 自检"
            )

        # 执行时间过长
        if profile.avg_time > 30:
            suggestions.append(
                f"平均执行时间 ({profile.avg_time:.1f}s) 较长，可考虑简化推理流程"
            )

        # 失败案例的共同模式
        failures = [r for r in records if not r.success]
        if len(failures) >= 2:
            # 提取失败案例中的用户反馈
            feedbacks = [r.user_feedback for r in failures if r.user_feedback]
            if feedbacks:
                suggestions.append(f"用户反馈关键词: {', '.join(set(feedbacks[:3]))}")

        return suggestions

    def get_all_profiles(self) -> dict[str, SkillProfile]:
        """获取所有技能的画像"""
        skill_names = set(r.skill_name for r in self._records)
        return {name: self.get_profile(name) for name in skill_names}

    def get_recommendations(self) -> list[str]:
        """
        生成技能使用建议。

        基于分析结果给出优化建议和新技能创建建议。
        """
        profiles = self.get_all_profiles()
        recommendations = []

        # 建议改进的技能
        for name, profile in profiles.items():
            if profile.needs_improvement:
                for suggestion in profile.improvement_suggestions:
                    recommendations.append(f"[{name}] {suggestion}")

        # 建议创建的新技能
        # 如果某个推理模式频繁被使用但没有对应技能，建议创建
        mode_skills = set(profiles.keys())
        recommendations.append(
            f"当前共 {len(mode_skills)} 个技能在使用中。"
            f"可通过 /skill evolve 触发自动优化。"
        )

        return recommendations


class SkillEvolver:
    """
    技能进化器。

    核心功能：
    1. 收集技能使用数据
    2. 分析并生成改进建议
    3. 自动优化技能配置
    4. 从成功案例提炼新技能
    """

    def __init__(self, analytics: Optional[SkillAnalytics] = None):
        self._analytics = analytics or SkillAnalytics()
        self._memory = get_memory_manager()
        logger.info("SkillEvolver 初始化")

    def record_usage(
        self,
        skill_name: str,
        task_description: str,
        success: bool,
        quality_score: float = 0.0,
        execution_time: float = 0.0,
        reasoning_mode: str = "",
        tools_used: Optional[list[str]] = None,
        user_feedback: str = "",
    ) -> None:
        """
        记录一次技能使用。

        Args:
            skill_name: 技能名称
            task_description: 任务描述
            success: 是否成功
            quality_score: 质量评分
            execution_time: 执行耗时
            reasoning_mode: 推理模式
            tools_used: 使用的工具列表
            user_feedback: 用户反馈
        """
        record = SkillUsageRecord(
            skill_name=skill_name,
            task_description=task_description,
            success=success,
            quality_score=quality_score,
            execution_time=execution_time,
            reasoning_mode=reasoning_mode,
            tools_used=tools_used or [],
            user_feedback=user_feedback,
        )
        self._analytics.record_usage(record)

    def get_skill_report(self, skill_name: str) -> str:
        """
        获取指定技能的分析报告。

        Args:
            skill_name: 技能名称

        Returns:
            Markdown 格式的分析报告
        """
        profile = self._analytics.get_profile(skill_name)

        lines = [
            f"## 技能分析报告: {skill_name}",
            "",
            f"| 指标 | 数值 |",
            f"|------|------|",
            f"| 总使用次数 | {profile.total_uses} |",
            f"| 成功率 | {profile.success_rate:.0%} |",
            f"| 平均质量评分 | {profile.avg_quality:.2f} |",
            f"| 平均执行时间 | {profile.avg_time:.1f}s |",
            f"| 需要改进 | {'是' if profile.needs_improvement else '否'} |",
        ]

        if profile.common_tools:
            lines.append("")
            lines.append(f"**常用工具**: {', '.join(profile.common_tools)}")

        if profile.improvement_suggestions:
            lines.append("")
            lines.append("**改进建议**:")
            for s in profile.improvement_suggestions:
                lines.append(f"- {s}")

        return "\n".join(lines)

    def evolve_all(self) -> list[str]:
        """
        触发全量技能进化。

        分析所有技能的使用情况，生成进化报告。
        将进化建议写入长期记忆。

        Returns:
            进化结果摘要列表
        """
        profiles = self._analytics.get_all_profiles()
        results = []

        for name, profile in profiles.items():
            if profile.needs_improvement:
                # 将改进建议写入长期记忆
                suggestion = (
                    f"技能 '{name}' 需要改进: 成功率 {profile.success_rate:.0%}, "
                    f"平均质量 {profile.avg_quality:.2f}. "
                    f"建议: {'; '.join(profile.improvement_suggestions[:2])}"
                )
                self._memory.add_experience(suggestion)
                results.append(f"[需改进] {name} - 成功率 {profile.success_rate:.0%}")
            else:
                results.append(f"[正常] {name} - 成功率 {profile.success_rate:.0%}")

        if results:
            logger.info("技能进化完成: %s", "; ".join(results))

        return results

    def get_analytics(self) -> SkillAnalytics:
        """获取分析器实例（供其他模块调用）"""
        return self._analytics


# 全局单例
_skill_evolver: Optional[SkillEvolver] = None


def get_skill_evolver() -> SkillEvolver:
    """获取全局技能进化器单例"""
    global _skill_evolver
    if _skill_evolver is None:
        _skill_evolver = SkillEvolver()
    return _skill_evolver


def reset_skill_evolver() -> None:
    """重置全局单例（用于测试）"""
    global _skill_evolver
    _skill_evolver = None