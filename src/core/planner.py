"""
规划器（Planner）：将复杂任务拆解为有序步骤列表。

使用 DeepSeek 等强模型进行任务分解，输出结构化的执行计划。
"""

from __future__ import annotations

import json
import logging
import time
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage

from .config import get_config
from .llm import LLMManager, get_llm_manager
from .plan import ExecutionPlan, PlanStep, StepStatus

logger = logging.getLogger(__name__)

# 规划器系统提示词
PLANNER_SYSTEM_PROMPT = """你是一个任务规划专家。你的职责是将用户的复杂目标拆解为清晰、可执行的步骤列表。

## 可用的 Agent
- **search**: 搜索调研 Agent，负责信息检索、网页阅读、数据收集
- **writer**: 内容创作 Agent，负责文章撰写、内容整理、格式化输出
- **default**: 通用 Agent，使用 ReAct 模式处理灵活任务

## 规划规则
1. 每个步骤必须明确、具体、可独立执行
2. 正确设置步骤间的依赖关系（后续步骤依赖前面步骤的结果）
3. 为每个步骤指定最合适的 Agent
4. 步骤数量建议 3~8 步，不要过于碎片化

## 输出格式
严格按以下 JSON 格式输出，不要添加任何其他内容：
```json
{
  "steps": [
    {
      "step_id": "1",
      "description": "步骤描述（告诉 Agent 具体要做什么）",
      "agent": "search",
      "expected_output": "期望得到什么结果",
      "dependencies": []
    },
    {
      "step_id": "2",
      "description": "基于搜索结果撰写报告",
      "agent": "writer",
      "expected_output": "完整的 Markdown 格式报告",
      "dependencies": ["1"]
    }
  ]
}
```"""


class Planner:
    """
    任务规划器。

    接收用户目标，调用强模型将目标拆解为结构化的执行计划。
    """

    def __init__(self, llm_manager: Optional[LLMManager] = None):
        self._llm = llm_manager or get_llm_manager()
        self._config = get_config()

    def plan(self, goal: str, context: str = "") -> ExecutionPlan:
        """
        将用户目标拆解为执行计划。

        Args:
            goal: 用户的原始目标
            context: 额外上下文（如之前的搜索结果、对话历史等）

        Returns:
            ExecutionPlan 结构化执行计划
        """
        logger.info("开始规划: %s", goal[:100])

        # 构建提示词
        user_prompt = f"请为以下目标制定执行计划：\n\n{goal}"
        if context:
            user_prompt += f"\n\n已有上下文：\n{context[:2000]}"

        messages = [
            SystemMessage(content=PLANNER_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        # 使用规划模型（优先 DeepSeek）
        llm_config = self._config.get_planner_llm()
        llm = self._llm._get_or_create(llm_config)
        response = llm.invoke(messages)
        text = response.content if hasattr(response, "content") else str(response)

        # 解析 JSON
        plan = self._parse_plan(goal, text)
        plan.created_at = time.time()

        logger.info(
            "规划完成: %d 个步骤 — %s",
            len(plan.steps),
            " → ".join(s.step_id for s in plan.steps),
        )
        return plan

    def replan(self, original_plan: ExecutionPlan, reason: str) -> ExecutionPlan:
        """
        根据执行过程中的反馈，重新规划剩余步骤。

        仅重新规划未完成的步骤，已完成的步骤保持不变。

        Args:
            original_plan: 原始计划
            reason: 需要重新规划的原因

        Returns:
            新的执行计划
        """
        logger.info("重新规划: %s", reason[:100])

        # 构建已完成步骤的上下文
        completed_context = []
        for step in original_plan.steps:
            if step.status == StepStatus.COMPLETED and step.result:
                completed_context.append(
                    f"步骤 {step.step_id}（{step.description}）的结果：\n{step.result[:500]}"
                )

        # 获取未完成的步骤
        pending = [s for s in original_plan.steps if s.status != StepStatus.COMPLETED]

        user_prompt = f"""原始目标：{original_plan.goal}

已完成的步骤：
{chr(10).join(completed_context) if completed_context else '（无）'}

需要重新规划的原因：{reason}

尚未完成的步骤：
{chr(10).join(f'- {s.step_id}: {s.description}' for s in pending)}

请仅重新规划尚未完成的步骤，保持已完成步骤的结果不变。输出 JSON 格式。"""

        messages = [
            SystemMessage(content=PLANNER_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        llm_config = self._config.get_planner_llm()
        llm = self._llm._get_or_create(llm_config)
        response = llm.invoke(messages)
        text = response.content if hasattr(response, "content") else str(response)

        # 解析新计划
        new_plan = self._parse_plan(original_plan.goal, text)

        # 合并已完成的步骤
        completed_steps = [s for s in original_plan.steps if s.status == StepStatus.COMPLETED]
        new_plan.steps = completed_steps + new_plan.steps
        new_plan.created_at = time.time()

        logger.info("重新规划完成: 保留 %d 步 + 新增 %d 步", len(completed_steps), len(new_plan.steps) - len(completed_steps))
        return new_plan

    def _parse_plan(self, goal: str, text: str) -> ExecutionPlan:
        """
        从 LLM 回复中解析出 ExecutionPlan。

        支持 LLM 在 JSON 周围添加 markdown 代码块标记。
        """
        # 提取 JSON（处理 ```json ... ``` 包裹）
        json_str = text.strip()
        if "```json" in json_str:
            json_str = json_str.split("```json")[1].split("```")[0].strip()
        elif "```" in json_str:
            json_str = json_str.split("```")[1].split("```")[0].strip()

        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.warning("JSON 解析失败，使用兜底计划: %s", e)
            return self._fallback_plan(goal)

        # 构建 PlanStep 列表
        steps = []
        for item in data.get("steps", []):
            step = PlanStep(
                step_id=str(item.get("step_id", len(steps) + 1)),
                description=item.get("description", ""),
                agent=item.get("agent", "default"),
                expected_output=item.get("expected_output", ""),
                dependencies=item.get("dependencies", []),
            )
            steps.append(step)

        if not steps:
            return self._fallback_plan(goal)

        return ExecutionPlan(goal=goal, steps=steps)

    def _fallback_plan(self, goal: str) -> ExecutionPlan:
        """
        当 LLM 输出无法解析时的兜底计划。
        直接将整个目标作为一个通用步骤。
        """
        logger.warning("使用兜底计划")
        return ExecutionPlan(
            goal=goal,
            steps=[
                PlanStep(
                    step_id="1",
                    description=goal,
                    agent="default",
                    expected_output="完成用户的目标",
                )
            ],
        )