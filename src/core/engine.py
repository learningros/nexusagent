"""
NexusAgent 统一编排引擎。

整合 Router → ReAct / Plan-and-Execute 的完整流程，
v1.0.0: 记忆系统、技能框架、Reflection、安全沙箱、
Human-in-the-Loop、可视化报告、MCP 协议、技能进化。
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from .config import get_config, AgentConfig
from .executor import Executor
from .human_loop import (
    HumanLoopManager, get_human_loop_manager,
    RiskLevel, reset_human_loop_manager,
)
from .llm import LLMManager
from .mcp_client import MCPBridge, get_mcp_bridge, reset_mcp_bridge
from .memory import MemoryManager, get_memory_manager
from .parallel import ParallelExecutor, ResultAggregator
from .plan import ExecutionPlan
from .planner import Planner
from .react_graph import ReActGraph
from .reflection import ReflectionEngine
from .report import ReportGenerator, ReportMeta, ReportSection
from .router import Router, ExecutionMode, RouteResult
from .skill_evolver import SkillEvolver, get_skill_evolver, reset_skill_evolver
from .skills import SkillRouter, get_skill_router
from ..tools.base import ToolRegistry

logger = logging.getLogger(__name__)


class NexusEngine:
    """
    NexusAgent 统一编排引擎 v1.0.0。

    接收用户输入，通过 Router 决定执行模式：
    - 简单任务 → ReAct 快速响应
    - 复杂任务 → Plan-and-Execute 多步规划执行

    v1.0.0 特性（完整）：
    - 记忆上下文自动注入（STM/MTM/LTM）
    - 技能切换与记忆域隔离
    - Reflection 质量自检
    - Human-in-the-Loop 高风险操作审批
    - 可视化 HTML 报告生成
    - MCP 协议外部工具扩展
    - 技能使用分析与进化
    """

    def __init__(
        self,
        llm_manager: Optional[LLMManager] = None,
        tool_registry: Optional[ToolRegistry] = None,
        use_parallel: bool = True,
    ):
        self._config = get_config()
        self._llm = llm_manager or LLMManager()
        self._tools = tool_registry or ToolRegistry()

        # 核心组件
        self._router = Router(self._llm)
        self._planner = Planner(self._llm)
        self._react = ReActGraph(self._llm, self._tools)
        self._executor = Executor(self._llm, self._tools)
        self._parallel = ParallelExecutor(max_workers=3) if use_parallel else None
        self._reflection = ReflectionEngine(self._llm)

        # v0.3.0 组件
        self._memory = get_memory_manager()
        self._skill_router = get_skill_router()

        # v1.0.0 新增组件
        self._human_loop = get_human_loop_manager()
        self._report_gen = ReportGenerator(
            output_dir=self._config.report_output_dir,
        )
        self._skill_evolver = get_skill_evolver()

        # MCP 桥接（按需加载）
        self._mcp_bridge: Optional[MCPBridge] = None
        if self._config.mcp_enabled:
            self._init_mcp()

        logger.info("NexusEngine v1.0.0 初始化完成 (parallel=%s, mcp=%s)",
                     use_parallel, self._config.mcp_enabled)

    def _init_mcp(self) -> None:
        """初始化 MCP 桥接器，加载配置文件中的 MCP Server"""
        import json, os
        mcp_file = self._config.mcp_servers_file
        if os.path.exists(mcp_file):
            try:
                with open(mcp_file, "r", encoding="utf-8") as f:
                    servers_config = json.load(f)
                self._mcp_bridge = MCPBridge(servers_config)
                results = self._mcp_bridge.connect_all()
                connected = sum(1 for v in results.values() if v)
                logger.info("MCP 初始化: %d/%d 个 Server 连接成功", connected, len(results))
            except Exception as e:
                logger.warning("MCP 配置加载失败: %s", e)
                self._mcp_bridge = None
        else:
            logger.info("MCP 配置文件不存在 (%s)，跳过 MCP 初始化", mcp_file)

    def run(self, user_input: str) -> str:
        """
        处理用户输入并返回结果。

        这是 NexusEngine 的主入口方法。
        """
        start_time = time.time()

        # 检查技能切换命令
        if user_input.strip().startswith("/skill "):
            skill_name = user_input.strip().split(" ", 1)[1]
            success = self._skill_router.switch(skill_name)
            if success:
                skill = self._skill_router.get_current()
                return f"已切换到 **{skill.display_name}** 技能。\n{skill.description}"
            else:
                available = ", ".join(s["name"] for s in self._skill_router.list_available())
                return f"技能 '{skill_name}' 不存在。可用技能: {available}"

        # 记录到短期记忆
        self._memory.add_to_stm(user_input, source="user")

        # 构建上下文（记忆 + 技能）
        context = self._build_context(user_input)
        enriched_input = self._enrich_input(user_input, context)

        # Step 1: 路由决策
        route_result = self._router.route(enriched_input)
        logger.info(
            "路由决策: mode=%s, confidence=%.2f, reason=%s",
            route_result.mode.value, route_result.confidence, route_result.reason,
        )

        # Step 2: 根据路由选择执行模式
        if route_result.mode == ExecutionMode.REACT:
            answer = self._run_react(enriched_input)
        else:
            answer = self._run_plan_execute(enriched_input)

        # Step 3: Reflection 质量自检（针对复杂输出）
        if route_result.mode == ExecutionMode.PLAN_EXECUTE:
            answer = self._reflection.reflect(answer, user_input)

        # Step 4: 记录交互到记忆
        current_skill = self._skill_router.get_current()
        topic = current_skill.memory_domain if current_skill else ""
        self._memory.record_interaction(user_input, answer, topic=topic)

        # Step 5: 记录技能使用（技能进化）
        if current_skill and self._config.skill_evolve_enabled:
            elapsed = time.time() - start_time
            self._skill_evolver.record_usage(
                skill_name=current_skill.name,
                task_description=user_input[:200],
                success=True,
                execution_time=elapsed,
                reasoning_mode=route_result.mode.value,
            )

        return answer

    def generate_report(
        self,
        title: str,
        content: str,
        output_filename: str = "",
        skill_used: str = "",
    ) -> str:
        """
        生成 HTML 可视化报告。

        Args:
            title: 报告标题
            content: Markdown 格式内容
            output_filename: 输出文件名
            skill_used: 使用的技能

        Returns:
            生成的文件路径
        """
        return self._report_gen.quick_report(
            title=title,
            content=content,
            output_filename=output_filename,
            skill_used=skill_used,
        )

    def generate_full_report(
        self,
        sections: list[ReportSection],
        meta: Optional[ReportMeta] = None,
        output_filename: str = "",
    ) -> str:
        """
        生成多章节完整报告。

        Args:
            sections: 报告章节列表
            meta: 报告元信息
            output_filename: 输出文件名

        Returns:
            生成的文件路径
        """
        return self._report_gen.generate(sections, meta, output_filename)

    def check_approval(
        self,
        tool_name: str,
        action_input: dict,
        risk_level: RiskLevel,
        reason: str = "",
    ) -> tuple[bool, Optional[dict]]:
        """
        检查操作是否需要人工审批。

        Args:
            tool_name: 工具名称
            action_input: 工具参数
            risk_level: 风险等级
            reason: 原因说明

        Returns:
            (approved, modified_input)
        """
        if not self._config.hitl_enabled:
            return True, None
        return self._human_loop.check_and_request(
            tool_name, action_input, risk_level, reason,
        )

    def handle_approval(self, request_id: str, approved: bool) -> bool:
        """处理审批响应"""
        return self._human_loop.handle_approval(request_id, approved)

    def get_pending_approval(self) -> Optional[dict]:
        """获取待处理的审批请求"""
        req = self._human_loop.get_pending_request()
        if req:
            return req.to_dict()
        return None

    def get_approval_stats(self) -> dict:
        """获取审批统计"""
        return self._human_loop.get_stats()

    def get_mcp_tools(self) -> list[dict]:
        """获取 MCP 外部工具列表"""
        if not self._mcp_bridge:
            return []
        return self._mcp_bridge.list_tools()

    def get_mcp_servers(self) -> list[dict]:
        """获取 MCP Server 状态"""
        if not self._mcp_bridge:
            return []
        return self._mcp_bridge.list_servers()

    def get_skill_evolve_report(self, skill_name: str = "") -> str:
        """
        获取技能进化报告。

        Args:
            skill_name: 指定技能名称，为空则触发全量进化

        Returns:
            报告文本
        """
        if skill_name:
            return self._skill_evolver.get_skill_report(skill_name)
        results = self._skill_evolver.evolve_all()
        if not results:
            return "暂无技能使用数据，无法生成进化报告。"
        return "\n".join(results)

    def _build_context(self, user_input: str) -> str:
        """构建完整的上下文（记忆 + 技能 + MCP）"""
        parts = []

        # 技能上下文
        current_skill = self._skill_router.get_current()
        if current_skill:
            skill_ctx = self._skill_router.get_memory_context()
            if skill_ctx:
                parts.append(skill_ctx)

        # 记忆上下文
        memory_ctx = self._memory.build_context(
            topic=current_skill.memory_domain if current_skill else ""
        )
        if memory_ctx:
            parts.append(memory_ctx)

        # MCP 工具上下文
        if self._mcp_bridge:
            mcp_desc = self._mcp_bridge.get_tools_description()
            if mcp_desc:
                parts.append(mcp_desc)

        return "\n\n".join(parts)

    def _enrich_input(self, user_input: str, context: str) -> str:
        """将上下文注入到用户输入中"""
        if not context:
            return user_input

        # 获取当前技能的系统提示
        current_skill = self._skill_router.get_current()
        skill_prompt = ""
        if current_skill and current_skill.system_prompt:
            skill_prompt = f"## 角色设定\n{current_skill.system_prompt}\n\n"

        return f"{skill_prompt}{context}\n\n## 用户请求\n{user_input}"

    def _run_react(self, user_input: str) -> str:
        """使用 ReAct 模式处理简单任务"""
        return self._react.run(user_input)

    def _run_plan_execute(self, user_input: str) -> str:
        """
        使用 Plan-and-Execute 模式处理复杂任务。
        """
        max_replans = 2

        # Step 1: 规划
        plan = self._planner.plan(user_input)

        for replan_attempt in range(max_replans + 1):
            # Step 2: 执行计划
            if self._parallel:
                result = self._parallel.execute_plan(plan, self._executor.execute_step)
            else:
                result = self._executor.execute_plan(plan)

            # Step 3: 检查是否需要重规划
            if not plan.needs_replan or replan_attempt >= max_replans:
                break

            logger.info("触发重规划 (第 %d 次): %s", replan_attempt + 1, plan.replan_reason)
            plan = self._planner.replan(plan, plan.replan_reason)

        # Step 4: 聚合结果
        aggregator = ResultAggregator()
        return aggregator.aggregate({}, plan)

    def get_last_route(self) -> Optional[RouteResult]:
        """获取最近一次的路由决策结果"""
        return self._router._last_route if hasattr(self._router, "_last_route") else None

    def get_current_skill(self) -> Optional[dict]:
        """获取当前技能信息"""
        skill = self._skill_router.get_current()
        if skill:
            return {
                "name": skill.name,
                "display_name": skill.display_name,
                "description": skill.description,
            }
        return None

    def switch_skill(self, skill_name: str) -> bool:
        """显式切换技能"""
        return self._skill_router.switch(skill_name)

    def list_skills(self) -> list[dict]:
        """列出所有可用技能"""
        return self._skill_router.list_available()

    def get_memory_summary(self) -> str:
        """获取记忆系统摘要"""
        parts = ["### 记忆系统状态"]

        stm = self._memory._stm
        parts.append(f"- 短期记忆: {len(stm)} 条")

        mtm = self._memory._mtm
        parts.append(f"- 中期记忆: {len(mtm.list_topics())} 个主题")

        ltm = self._memory._ltm
        profile = ltm.get_profile_text()
        if profile:
            parts.append(f"- 长期记忆: 已建立用户画像")
        else:
            parts.append(f"- 长期记忆: 暂无画像")

        return "\n".join(parts)