"""NexusAgent Phase 2 测试：计划模型、路由器、并行执行、结果聚合"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ==================== 计划模型测试 ====================

class TestExecutionPlan:
    """ExecutionPlan 数据结构测试"""

    def test_create_plan(self):
        """测试创建计划"""
        from src.core.plan import ExecutionPlan, PlanStep, StepStatus
        plan = ExecutionPlan(
            goal="测试目标",
            steps=[
                PlanStep(step_id="1", description="步骤一"),
                PlanStep(step_id="2", description="步骤二", dependencies=["1"]),
            ],
        )
        assert plan.goal == "测试目标"
        assert len(plan.steps) == 2

    def test_get_ready_steps(self):
        """测试获取可执行步骤（无依赖的先就绪）"""
        from src.core.plan import ExecutionPlan, PlanStep, StepStatus
        plan = ExecutionPlan(steps=[
            PlanStep(step_id="1", description="搜索"),
            PlanStep(step_id="2", description="写作", dependencies=["1"]),
            PlanStep(step_id="3", description="搜索2"),
        ])
        ready = plan.get_ready_steps()
        assert len(ready) == 2  # 步骤1和3无依赖

    def test_get_ready_after_completion(self):
        """测试完成步骤后依赖解除"""
        from src.core.plan import ExecutionPlan, PlanStep, StepStatus
        plan = ExecutionPlan(steps=[
            PlanStep(step_id="1", description="搜索", status=StepStatus.COMPLETED),
            PlanStep(step_id="2", description="写作", dependencies=["1"]),
        ])
        ready = plan.get_ready_steps()
        assert len(ready) == 1
        assert ready[0].step_id == "2"

    def test_get_progress(self):
        """测试进度摘要"""
        from src.core.plan import ExecutionPlan, PlanStep, StepStatus
        plan = ExecutionPlan(steps=[
            PlanStep(step_id="1", description="搜索", status=StepStatus.COMPLETED),
            PlanStep(step_id="2", description="写作", status=StepStatus.PENDING),
            PlanStep(step_id="3", description="排版", status=StepStatus.FAILED),
        ])
        progress = plan.get_progress()
        assert "1/3" in progress
        assert "1 失败" in progress

    def test_serialization(self):
        """测试 JSON 序列化和反序列化"""
        from src.core.plan import ExecutionPlan, PlanStep
        plan = ExecutionPlan(
            goal="序列化测试",
            steps=[PlanStep(step_id="1", description="步骤")],
            created_at=1234.5,
        )
        json_str = plan.to_json()
        restored = ExecutionPlan.from_json(json_str)
        assert restored.goal == "序列化测试"
        assert restored.steps[0].description == "步骤"
        assert restored.created_at == 1234.5

    def test_step_status_enum(self):
        """测试步骤状态枚举"""
        from src.core.plan import StepStatus
        assert StepStatus.PENDING.value == "pending"
        assert StepStatus.COMPLETED.value == "completed"
        assert StepStatus.FAILED.value == "failed"


# ==================== 路由器测试 ====================

class TestRouter:
    """Router 智能路由测试（仅测试规则路由，不调用 LLM）"""

    def test_simple_command_routes_to_react(self):
        """测试简单命令路由到 ReAct"""
        from src.core.router import Router, ExecutionMode
        router = Router()
        result = router.route("今天天气怎么样")
        assert result.mode == ExecutionMode.REACT
        assert result.confidence > 0.7

    def test_complex_task_routes_to_plan_execute(self):
        """测试复杂任务路由到 Plan-and-Execute"""
        from src.core.router import Router, ExecutionMode
        router = Router()
        result = router.route("调研2026年AI Agent框架格局并写一份分析报告")
        assert result.mode == ExecutionMode.PLAN_EXECUTE
        assert result.confidence > 0.8

    def test_keyword_analysis_routes_to_plan(self):
        """测试关键词触发路由"""
        from src.core.router import Router, ExecutionMode
        router = Router()
        result = router.route("帮我对比分析 React 和 Vue 的优劣势")
        assert result.mode == ExecutionMode.PLAN_EXECUTE

    def test_keyword_report_routes_to_plan(self):
        """测试'报告'关键词触发路由"""
        from src.core.router import Router, ExecutionMode
        router = Router()
        result = router.route("做一份市场调研报告")
        assert result.mode == ExecutionMode.PLAN_EXECUTE

    def test_short_input_routes_to_react(self):
        """测试短输入路由到 ReAct"""
        from src.core.router import Router, ExecutionMode
        router = Router()
        result = router.route("你好")
        assert result.mode == ExecutionMode.REACT

    def test_explicit_plan_command(self):
        """测试显式 /plan 命令"""
        from src.core.router import Router, ExecutionMode
        router = Router()
        result = router.route("/plan 帮我做个调研")
        assert result.mode == ExecutionMode.PLAN_EXECUTE
        assert result.confidence == 1.0

    def test_last_route_recorded(self):
        """测试路由结果被记录"""
        from src.core.router import Router
        router = Router()
        router.route("测试")
        assert router._last_route is not None


# ==================== 并行执行测试 ====================

class TestParallelExecutor:
    """ParallelExecutor 并行执行测试"""

    def test_sequential_dependency(self):
        """测试有依赖的顺序执行"""
        from src.core.parallel import ParallelExecutor
        from src.core.plan import ExecutionPlan, PlanStep, StepStatus

        plan = ExecutionPlan(steps=[
            PlanStep(step_id="1", description="步骤1"),
            PlanStep(step_id="2", description="步骤2", dependencies=["1"]),
        ])

        call_order = []

        def mock_executor(step, context):
            call_order.append(step.step_id)
            step.status = StepStatus.COMPLETED
            step.result = f"结果{step.step_id}"
            return step.result

        executor = ParallelExecutor(max_workers=2)
        executor.execute_plan(plan, mock_executor)

        assert call_order == ["1", "2"]  # 必须按依赖顺序

    def test_parallel_no_dependency(self):
        """测试无依赖的并行执行"""
        from src.core.parallel import ParallelExecutor
        from src.core.plan import ExecutionPlan, PlanStep, StepStatus

        plan = ExecutionPlan(steps=[
            PlanStep(step_id="1", description="步骤1"),
            PlanStep(step_id="2", description="步骤2"),
            PlanStep(step_id="3", description="步骤3"),
        ])

        call_order = []

        def mock_executor(step, context):
            call_order.append(step.step_id)
            step.status = StepStatus.COMPLETED
            step.result = f"结果{step.step_id}"
            return step.result

        executor = ParallelExecutor(max_workers=3)
        executor.execute_plan(plan, mock_executor)

        # 无依赖时应全部执行
        assert len(call_order) == 3
        assert set(call_order) == {"1", "2", "3"}

    def test_mixed_dependency(self):
        """测试混合依赖场景"""
        from src.core.parallel import ParallelExecutor
        from src.core.plan import ExecutionPlan, PlanStep, StepStatus

        plan = ExecutionPlan(steps=[
            PlanStep(step_id="1", description="搜索A"),
            PlanStep(step_id="2", description="搜索B"),
            PlanStep(step_id="3", description="汇总", dependencies=["1", "2"]),
        ])

        call_order = []

        def mock_executor(step, context):
            call_order.append(step.step_id)
            step.status = StepStatus.COMPLETED
            step.result = f"结果{step.step_id}"
            return step.result

        executor = ParallelExecutor(max_workers=3)
        executor.execute_plan(plan, mock_executor)

        # 步骤3必须在1和2之后
        assert call_order[-1] == "3"
        assert set(call_order[:2]) == {"1", "2"}


# ==================== 结果聚合测试 ====================

class TestResultAggregator:
    """ResultAggregator 测试"""

    def test_aggregate_completed(self):
        """测试聚合已完成的结果"""
        from src.core.parallel import ResultAggregator
        from src.core.plan import ExecutionPlan, PlanStep, StepStatus

        plan = ExecutionPlan(
            goal="测试聚合",
            steps=[
                PlanStep(step_id="1", description="搜索", status=StepStatus.COMPLETED, result="找到了3篇文章"),
                PlanStep(step_id="2", description="写作", status=StepStatus.COMPLETED, result="报告已完成"),
            ],
        )

        result = ResultAggregator.aggregate({}, plan)
        assert "测试聚合" in result
        assert "找到了3篇文章" in result
        assert "报告已完成" in result
        assert "2 步完成" in result

    def test_aggregate_with_failure(self):
        """测试聚合包含失败步骤"""
        from src.core.parallel import ResultAggregator
        from src.core.plan import ExecutionPlan, PlanStep, StepStatus

        plan = ExecutionPlan(
            goal="测试失败",
            steps=[
                PlanStep(step_id="1", description="搜索", status=StepStatus.COMPLETED, result="ok"),
                PlanStep(step_id="2", description="写作", status=StepStatus.FAILED, error="超时"),
            ],
        )

        result = ResultAggregator.aggregate({}, plan)
        assert "执行失败" in result
        assert "超时" in result
        assert "1 步失败" in result


# ==================== SubAgent 测试 ====================

class TestSubAgent:
    """SubAgent 基类和内置 Agent 测试"""

    def test_search_agent_tools(self):
        """测试 SearchAgent 配备了正确的工具"""
        from src.core.agents import SearchAgent
        agent = SearchAgent()
        tools = agent.get_tool_names()
        assert "web_search" in tools
        assert "web_fetch" in tools

    def test_writer_agent_tools(self):
        """测试 WriterAgent 配备了正确的工具"""
        from src.core.agents import WriterAgent
        agent = WriterAgent()
        tools = agent.get_tool_names()
        assert "file_write" in tools

    def test_agent_properties(self):
        """测试 Agent 属性"""
        from src.core.agents import SearchAgent, WriterAgent
        search = SearchAgent()
        assert search.name == "search"
        assert "搜索" in search.role

        writer = WriterAgent()
        assert writer.name == "writer"
        assert "创作" in writer.role


# ==================== 配置增强测试 ====================

class TestConfigPhase2:
    """Phase 2 新增的配置方法测试"""

    def test_get_planner_llm(self):
        """测试获取规划模型配置"""
        from src.core.config import AgentConfig
        config = AgentConfig()
        result = config.get_planner_llm()
        assert result.model is not None

    def test_get_executor_llm(self):
        """测试获取执行模型配置"""
        from src.core.config import AgentConfig
        config = AgentConfig()
        result = config.get_executor_llm()
        assert result.model is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])