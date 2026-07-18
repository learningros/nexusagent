"""
并行执行引擎和结果聚合器。

支持无依赖的子任务同时执行，并将多个 Agent 的输出汇总为最终结果。
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from .config import get_config
from .plan import ExecutionPlan, PlanStep, StepStatus

logger = logging.getLogger(__name__)


class ParallelExecutor:
    """
    并行执行引擎。

    分析计划步骤间的依赖关系，将无依赖的步骤并行执行。
    """

    def __init__(self, max_workers: int = 3):
        self._max_workers = max_workers

    def execute_plan(self, plan: ExecutionPlan, step_executor) -> str:
        """
        执行完整计划，自动并行化无依赖的步骤。

        Args:
            plan: 执行计划
            step_executor: 步骤执行函数，签名: (step, context) -> str

        Returns:
            所有步骤的汇总结果
        """
        logger.info("并行执行计划: %d 个步骤, 最大并发: %d", len(plan.steps), self._max_workers)
        start_time = time.time()

        context_parts: dict[str, str] = {}
        results: list[str] = []

        while True:
            # 获取可执行的步骤（依赖已满足且为 PENDING）
            ready_steps = plan.get_ready_steps()

            if not ready_steps:
                # 检查是否所有步骤都已完成
                all_done = all(
                    s.status in (StepStatus.COMPLETED, StepStatus.FAILED, StepStatus.SKIPPED)
                    for s in plan.steps
                )
                if all_done:
                    break
                # 存在无法执行的步骤（依赖未满足但前置步骤也失败了）
                logger.warning("存在无法执行的步骤，终止计划")
                break

            # 收集每个步骤的上下文
            step_contexts = {}
            for step in ready_steps:
                if step.dependencies:
                    deps = [context_parts.get(dep, "") for dep in step.dependencies]
                    step_contexts[step.step_id] = "\n\n".join(d for d in deps if d)
                else:
                    step_contexts[step.step_id] = ""

            # 并行执行所有就绪步骤
            if len(ready_steps) == 1:
                # 单步骤无需线程池
                step = ready_steps[0]
                result = step_executor(step, step_contexts[step.step_id])
                context_parts[step.step_id] = f"步骤 {step.step_id} 的结果：\n{result}"
                results.append(f"### 步骤 {step.step_id}: {step.description}\n{result}")
            else:
                # 多步骤并行
                with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
                    futures = {
                        pool.submit(
                            step_executor, step, step_contexts[step.step_id]
                        ): step
                        for step in ready_steps
                    }

                    for future in as_completed(futures):
                        step = futures[future]
                        try:
                            result = future.result()
                            context_parts[step.step_id] = f"步骤 {step.step_id} 的结果：\n{result}"
                            results.append(f"### 步骤 {step.step_id}: {step.description}\n{result}")
                        except Exception as e:
                            step.status = StepStatus.FAILED
                            step.error = str(e)
                            logger.error("并行步骤 %s 失败: %s", step.step_id, e)
                            results.append(f"### 步骤 {step.step_id}: {step.description}\n执行失败: {e}")

        elapsed = time.time() - start_time
        logger.info("并行执行完成: %s (%.2fs)", plan.get_progress(), elapsed)
        return "\n\n".join(results)


class ResultAggregator:
    """
    结果聚合器。

    将多个子 Agent 的输出汇总为统一的最终结果。
    """

    @staticmethod
    def aggregate(step_results: dict[str, str], plan: ExecutionPlan) -> str:
        """
        聚合多个步骤的结果。

        按步骤顺序拼接结果，添加摘要头部。

        Args:
            step_results: {step_id: result} 的结果字典
            plan: 原始执行计划

        Returns:
            聚合后的最终结果
        """
        parts = [f"# {plan.goal}\n"]

        completed = 0
        failed = 0

        for step in plan.steps:
            result = step.result or step_results.get(step.step_id, "")
            if step.status == StepStatus.COMPLETED:
                completed += 1
                parts.append(f"## {step.description}\n\n{result}")
            elif step.status == StepStatus.FAILED:
                failed += 1
                parts.append(f"## {step.description}\n\n**执行失败**: {step.error}")

        # 添加执行摘要
        summary = f"\n---\n*执行摘要: {completed} 步完成, {failed} 步失败, 共 {len(plan.steps)} 步*"
        parts.append(summary)

        return "\n\n".join(parts)