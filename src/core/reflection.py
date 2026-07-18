"""
Reflection 质量自检模块。

实现 Evaluator（评估）+ Improver（改进）+ Reflexion（经验沉淀）的闭环。
用于对 Agent 输出进行自检、迭代改进和质量保障。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage

from .config import get_config
from .llm import LLMManager, get_llm_manager
from .memory import get_memory_manager

logger = logging.getLogger(__name__)


@dataclass
class QualityScore:
    """质量评分结果"""
    accuracy: float      # 准确性 (0-1)
    completeness: float  # 完整性 (0-1)
    format_quality: float  # 格式规范性 (0-1)
    overall: float       # 综合评分 (0-1)
    issues: list[str]    # 发现的问题列表
    suggestions: list[str]  # 改进建议


# Evaluator 系统提示词
EVALUATOR_PROMPT = """你是一个严格的质量评估专家。请评估以下输出的质量。

## 评估维度
1. **准确性 (accuracy)**: 内容是否事实正确，有无编造信息
2. **完整性 (completeness)**: 是否覆盖了用户要求的所有方面
3. **格式质量 (format)**: 结构是否清晰，排版是否规范

## 评分标准
- 0.0-0.3: 严重问题，需要大幅重写
- 0.3-0.6: 有明显缺陷，需要改进
- 0.6-0.8: 基本合格，有小问题
- 0.8-1.0: 优秀

## 输出格式
严格按以下 JSON 格式输出：
```json
{
  "accuracy": 0.0,
  "completeness": 0.0,
  "format_quality": 0.0,
  "overall": 0.0,
  "issues": ["问题描述1", "问题描述2"],
  "suggestions": ["改进建议1", "改进建议2"]
}
```"""


class Evaluator:
    """
    质量评估器。

    对 Agent 的输出进行多维度质量评分。
    """

    def __init__(self, llm_manager: Optional[LLMManager] = None):
        self._llm = llm_manager or get_llm_manager()
        self._config = get_config()

    def evaluate(self, output: str, original_task: str, expected_format: str = "") -> QualityScore:
        """
        评估输出质量。

        Args:
            output: Agent 的输出内容
            original_task: 原始任务描述
            expected_format: 期望的输出格式（可选）

        Returns:
            QualityScore 质量评分
        """
        prompt = f"""## 原始任务
{original_task}

## 期望格式
{expected_format or "无特殊要求"}

## 待评估的输出
{output[:3000]}

请评估上述输出的质量。"""

        messages = [
            SystemMessage(content=EVALUATOR_PROMPT),
            HumanMessage(content=prompt),
        ]

        llm_config = self._config.get_executor_llm()
        llm = self._llm._get_or_create(llm_config)

        try:
            response = llm.invoke(messages)
            text = response.content if hasattr(response, "content") else str(response)
            return self._parse_evaluation(text)
        except Exception as e:
            logger.error("评估失败: %s", e)
            return QualityScore(
                accuracy=0.5, completeness=0.5, format_quality=0.5,
                overall=0.5, issues=["评估过程出错"], suggestions=[],
            )

    def _parse_evaluation(self, text: str) -> QualityScore:
        """解析评估响应"""
        json_str = text.strip()
        if "```json" in json_str:
            json_str = json_str.split("```json")[1].split("```")[0].strip()
        elif "```" in json_str:
            json_str = json_str.split("```")[1].split("```")[0].strip()

        try:
            data = json.loads(json_str)
            return QualityScore(
                accuracy=float(data.get("accuracy", 0.5)),
                completeness=float(data.get("completeness", 0.5)),
                format_quality=float(data.get("format_quality", 0.5)),
                overall=float(data.get("overall", 0.5)),
                issues=data.get("issues", []),
                suggestions=data.get("suggestions", []),
            )
        except (json.JSONDecodeError, ValueError, TypeError) as e:
            logger.warning("评估解析失败: %s", e)
            return QualityScore(
                accuracy=0.5, completeness=0.5, format_quality=0.5,
                overall=0.5, issues=["评估响应解析失败"], suggestions=[],
            )


# Improver 系统提示词
IMPROVER_PROMPT = """你是一个内容改进专家。根据评估反馈，改进原始输出。

## 改进原则
1. 修复所有准确性问题（事实错误、编造信息）
2. 补充缺失的内容，确保完整性
3. 优化格式和结构，提升可读性
4. 保留原始输出的正确部分，不要过度修改

## 输出格式
直接输出改进后的内容，不要添加任何解释。"""


class Improver:
    """
    内容改进器。

    根据评估反馈，迭代改进 Agent 的输出。
    """

    def __init__(self, llm_manager: Optional[LLMManager] = None):
        self._llm = llm_manager or get_llm_manager()
        self._config = get_config()

    def improve(self, output: str, score: QualityScore, original_task: str) -> str:
        """
        根据评估反馈改进输出。

        Args:
            output: 原始输出
            score: 质量评分（包含问题和建议）
            original_task: 原始任务描述

        Returns:
            改进后的输出
        """
        issues_text = "\n".join(f"- {i}" for i in score.issues) if score.issues else "无明显问题"
        suggestions_text = "\n".join(f"- {s}" for s in score.suggestions) if score.suggestions else "无特别建议"

        prompt = f"""## 原始任务
{original_task}

## 原始输出
{output[:3000]}

## 评估发现的问题
{issues_text}

## 改进建议
{suggestions_text}

请改进上述输出。直接输出改进后的内容。"""

        messages = [
            SystemMessage(content=IMPROVER_PROMPT),
            HumanMessage(content=prompt),
        ]

        llm_config = self._config.get_executor_llm()
        llm = self._llm._get_or_create(llm_config)

        try:
            response = llm.invoke(messages)
            improved = response.content if hasattr(response, "content") else str(response)
            logger.info("改进完成: 原始评分 %.2f", score.overall)
            return improved
        except Exception as e:
            logger.error("改进失败: %s", e)
            return output


class ReflectionEngine:
    """
    Reflection 引擎：Evaluator + Improver + Reflexion 的完整闭环。

    工作流程：
    1. 评估输出质量
    2. 如果质量不达标，迭代改进
    3. 将改进经验沉淀到长期记忆
    """

    def __init__(
        self,
        llm_manager: Optional[LLMManager] = None,
        max_iterations: Optional[int] = None,
        quality_threshold: Optional[float] = None,
    ):
        self._config = get_config()
        self._evaluator = Evaluator(llm_manager)
        self._improver = Improver(llm_manager)
        self._memory = get_memory_manager()
        self._max_iterations = max_iterations or self._config.reflection_max_iterations
        self._threshold = quality_threshold or self._config.reflection_quality_threshold

    def reflect(self, output: str, original_task: str, expected_format: str = "") -> str:
        """
        对输出进行 Reflection 闭环处理。

        Args:
            output: Agent 的原始输出
            original_task: 原始任务描述
            expected_format: 期望的输出格式

        Returns:
            经过 Reflection 处理后的最终输出
        """
        if not self._config.reflection_enabled:
            return output

        current_output = output
        best_output = output
        best_score = 0.0

        for iteration in range(self._max_iterations):
            logger.info("Reflection 迭代 %d/%d", iteration + 1, self._max_iterations)

            # 评估
            score = self._evaluator.evaluate(current_output, original_task, expected_format)
            logger.info(
                "质量评分: overall=%.2f, accuracy=%.2f, completeness=%.2f, format=%.2f",
                score.overall, score.accuracy, score.completeness, score.format_quality,
            )

            # 记录最佳输出
            if score.overall > best_score:
                best_score = score.overall
                best_output = current_output

            # 检查是否达标
            if score.overall >= self._threshold:
                logger.info("质量达标 (%.2f >= %.2f)，Reflection 结束", score.overall, self._threshold)
                break

            # 检查是否还有改进空间
            if not score.issues and not score.suggestions:
                logger.info("无改进建议，Reflection 结束")
                break

            # 改进
            current_output = self._improver.improve(current_output, score, original_task)

        # Reflexion：将经验沉淀到长期记忆
        if best_score < self._threshold:
            self._record_failure_experience(original_task, best_score)
        else:
            self._record_success_experience(original_task, best_score)

        return best_output

    def _record_failure_experience(self, task: str, score: float) -> None:
        """记录失败经验"""
        experience = f"任务 '{task[:50]}...' 经过 {self._max_iterations} 轮改进仍未达标 (评分 {score:.2f})"
        self._memory.add_experience(experience, memory_type="failure")
        logger.info("Reflexion: 记录失败经验")

    def _record_success_experience(self, task: str, score: float) -> None:
        """记录成功经验"""
        experience = f"任务 '{task[:50]}...' 通过 Reflection 达到评分 {score:.2f}"
        self._memory.add_experience(experience, memory_type="success")
        logger.info("Reflexion: 记录成功经验")

    def quick_check(self, output: str, task: str) -> bool:
        """
        快速质量检查，返回是否达标。

        用于不需要改进、只需要判断的场景。
        """
        score = self._evaluator.evaluate(output, task)
        return score.overall >= self._threshold