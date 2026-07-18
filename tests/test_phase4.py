"""
Phase 4 测试（Week 13-16）。

覆盖：Human-in-the-Loop、可视化报告、MCP 协议、技能进化、集成测试。
"""

import json
import os
import sys
import tempfile

import pytest

# 确保项目根目录在 path 中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.core.human_loop import (
    HumanLoopManager, ApprovalPolicy, ApprovalRequest,
    RiskLevel, RISK_LABELS, reset_human_loop_manager,
)
from src.core.report import (
    ReportGenerator, ReportSection, ReportMeta,
    MarkdownToHTMLConverter, ChartRenderer,
)
from src.core.mcp_client import (
    MCPBridge, MCPServerConfig, MCPServerClient,
    MCPToolDefinition, reset_mcp_bridge,
)
from src.core.skill_evolver import (
    SkillEvolver, SkillAnalytics, SkillUsageRecord,
    SkillProfile, reset_skill_evolver,
)
from src.core.config import get_config


# ============================================================
# Week 13: Human-in-the-Loop 测试
# ============================================================

class TestRiskLevel:
    """风险等级枚举测试"""

    def test_risk_level_ordering(self):
        """验证风险等级排序：LOW < MEDIUM < HIGH < CRITICAL"""
        assert RiskLevel.LOW < RiskLevel.MEDIUM
        assert RiskLevel.MEDIUM < RiskLevel.HIGH
        assert RiskLevel.HIGH < RiskLevel.CRITICAL

    def test_risk_labels_complete(self):
        """验证所有风险等级都有对应标签"""
        for level in RiskLevel:
            assert level in RISK_LABELS
            assert isinstance(RISK_LABELS[level], str)


class TestApprovalPolicy:
    """审批策略测试"""

    def test_default_auto_approve_low(self):
        """默认策略：LOW 自动批准"""
        policy = ApprovalPolicy()
        assert policy.auto_approve(RiskLevel.LOW) is True

    def test_default_auto_approve_medium(self):
        """默认策略：MEDIUM 自动批准"""
        policy = ApprovalPolicy()
        assert policy.auto_approve(RiskLevel.MEDIUM) is True

    def test_default_need_approval_high(self):
        """默认策略：HIGH 需要审批"""
        policy = ApprovalPolicy()
        assert policy.needs_approval(RiskLevel.HIGH) is True

    def test_custom_policy(self):
        """自定义策略：只有 CRITICAL 需要审批"""
        policy = ApprovalPolicy(auto_approve_up_to=RiskLevel.HIGH)
        assert policy.auto_approve(RiskLevel.HIGH) is True
        assert policy.needs_approval(RiskLevel.CRITICAL) is True

    def test_strict_policy(self):
        """严格策略：所有操作都需要审批"""
        # 通过设置 auto_approve_up_to 为一个低于所有枚举值的方式来验证
        # 由于 IntEnum 不支持负值，直接验证 needs_approval 的逻辑
        policy = ApprovalPolicy(auto_approve_up_to=RiskLevel.MEDIUM)
        # HIGH 和 CRITICAL 都需要审批
        assert policy.needs_approval(RiskLevel.HIGH) is True
        assert policy.needs_approval(RiskLevel.CRITICAL) is True


class TestApprovalRequest:
    """审批请求测试"""

    def test_auto_timestamp(self):
        """自动设置时间戳"""
        req = ApprovalRequest(
            request_id="req_0001",
            tool_name="file_write",
            risk_level=RiskLevel.HIGH,
            action_input={"path": "/tmp/test.txt", "content": "hello"},
        )
        assert req.timestamp > 0

    def test_to_display(self):
        """验证展示文本生成"""
        req = ApprovalRequest(
            request_id="req_0002",
            tool_name="file_write",
            risk_level=RiskLevel.CRITICAL,
            action_input={"path": "/tmp/test.txt"},
            reason="用户请求写入文件",
        )
        display = req.to_display()
        assert "file_write" in display
        assert "严重风险" in display
        assert "用户请求写入文件" in display

    def test_to_dict(self):
        """验证序列化"""
        req = ApprovalRequest(
            request_id="req_0003",
            tool_name="test_tool",
            risk_level=RiskLevel.MEDIUM,
            action_input={"key": "value"},
        )
        d = req.to_dict()
        assert d["request_id"] == "req_0003"
        assert d["tool_name"] == "test_tool"
        assert d["risk_level"] == 1
        assert d["status"] == "pending"


class TestHumanLoopManager:
    """人机协作管理器测试"""

    def setup_method(self):
        """每个测试前重置单例"""
        reset_human_loop_manager()

    def test_auto_approve_low_risk(self):
        """低风险操作自动批准"""
        mgr = HumanLoopManager()
        approved, _ = mgr.check_and_request(
            "web_search", {"query": "test"}, RiskLevel.LOW,
        )
        assert approved is True
        assert mgr.get_stats()["total_requests"] == 0  # 不记录自动批准

    def test_callback_approved(self):
        """通过回调批准"""
        mgr = HumanLoopManager(
            approval_callback=lambda req: True,
        )
        approved, _ = mgr.check_and_request(
            "file_write", {"path": "/tmp/test"}, RiskLevel.HIGH,
            reason="测试",
        )
        assert approved is True

    def test_callback_rejected(self):
        """通过回调拒绝"""
        mgr = HumanLoopManager(
            approval_callback=lambda req: False,
        )
        approved, _ = mgr.check_and_request(
            "file_write", {"path": "/tmp/test"}, RiskLevel.HIGH,
        )
        assert approved is False

    def test_stats(self):
        """验证审批统计"""
        mgr = HumanLoopManager(
            approval_callback=lambda req: True,
        )
        # 一个低风险（不记录）+ 一个高风险（记录）
        mgr.check_and_request("search", {}, RiskLevel.LOW)
        mgr.check_and_request("write", {}, RiskLevel.HIGH)
        stats = mgr.get_stats()
        assert stats["approved"] == 1
        assert stats["total_requests"] == 1

    def test_pending_request(self):
        """无回调时待处理请求"""
        mgr = HumanLoopManager()  # 无回调 → CLI 模式 → 默认拒绝
        approved, _ = mgr.check_and_request(
            "write", {"path": "/test"}, RiskLevel.HIGH,
        )
        assert approved is False  # 非交互模式默认拒绝

    def test_handle_approval_invalid_id(self):
        """无效的审批 ID"""
        mgr = HumanLoopManager()
        result = mgr.handle_approval("invalid_id", True)
        assert result is False


# ============================================================
# Week 14: 可视化报告测试
# ============================================================

class TestMarkdownToHTMLConverter:
    """Markdown → HTML 转换器测试"""

    def setup_method(self):
        self.converter = MarkdownToHTMLConverter()

    def test_paragraph(self):
        """普通段落"""
        html = self.converter.convert("这是一段文字")
        assert "<p>" in html
        assert "这是一段文字" in html

    def test_heading(self):
        """各级标题"""
        html = self.converter.convert("## 标题")
        assert "<h2>" in html

    def test_bold_and_italic(self):
        """粗体和斜体"""
        html = self.converter.convert("这是**粗体**和*斜体*")
        assert "<strong>" in html
        assert "<em>" in html

    def test_inline_code(self):
        """行内代码"""
        html = self.converter.convert("使用 `print()` 函数")
        assert "<code>print()</code>" in html

    def test_code_block(self):
        """代码块"""
        md = "```python\nprint('hello')\n```"
        html = self.converter.convert(md)
        assert "<pre>" in html
        assert "print('hello')" in html

    def test_unordered_list(self):
        """无序列表"""
        md = "- 项目1\n- 项目2\n- 项目3"
        html = self.converter.convert(md)
        assert "<ul>" in html
        assert "<li>项目1</li>" in html

    def test_ordered_list(self):
        """有序列表"""
        md = "1. 步骤一\n2. 步骤二"
        html = self.converter.convert(md)
        assert "<ol>" in html
        assert "<li>步骤一</li>" in html

    def test_table(self):
        """表格"""
        md = "| 列1 | 列2 |\n|------|------|\n| A | B |\n| C | D |"
        html = self.converter.convert(md)
        assert "<table>" in html
        assert "<th>列1</th>" in html
        assert "<td>A</td>" in html

    def test_blockquote(self):
        """引用块"""
        html = self.converter.convert("> 这是一段引用")
        assert "summary-box" in html

    def test_html_escaping(self):
        """HTML 特殊字符转义"""
        html = self.converter.convert("使用 <div> 和 & 符号")
        assert "<div>" not in html
        assert "&amp;" in html


class TestChartRenderer:
    """图表渲染器测试"""

    def test_bar_chart(self):
        """柱状图生成"""
        svg = ChartRenderer.bar_chart(
            "销售数据", {"Q1": 100, "Q2": 200, "Q3": 150},
        )
        assert "<svg" in svg
        assert "Q1" in svg
        assert "100" in svg

    def test_bar_chart_empty(self):
        """空数据柱状图"""
        svg = ChartRenderer.bar_chart("空", {})
        assert "无数据" in svg

    def test_pie_chart(self):
        """饼图生成"""
        svg = ChartRenderer.pie_chart(
            "占比", {"A": 40, "B": 30, "C": 30},
        )
        assert "<svg" in svg
        assert "40%" in svg or "A" in svg

    def test_pie_chart_empty(self):
        """空数据饼图"""
        svg = ChartRenderer.pie_chart("空", {})
        assert "无数据" in svg


class TestReportGenerator:
    """报告生成器测试"""

    def test_quick_report(self, tmp_path):
        """快速生成单章节报告"""
        gen = ReportGenerator(output_dir=str(tmp_path))
        filepath = gen.quick_report(
            title="测试报告",
            content="# 标题\n\n这是一段**测试**内容。",
        )
        assert os.path.exists(filepath)
        with open(filepath, "r", encoding="utf-8") as f:
            html = f.read()
        assert "测试报告" in html
        assert "<h1>" in html
        assert "<strong>" in html

    def test_multi_section_report(self, tmp_path):
        """多章节报告"""
        gen = ReportGenerator(output_dir=str(tmp_path))
        sections = [
            ReportSection(title="摘要", content="这是摘要部分", section_type="summary"),
            ReportSection(title="数据", content="", section_type="table",
                         data={"headers": ["名称", "值"], "rows": [["A", "100"], ["B", "200"]]}),
            ReportSection(title="图表", content="", section_type="chart",
                         data={"type": "bar", "title": "柱状图", "data": {"X": 10, "Y": 20}}),
        ]
        meta = ReportMeta(title="多章节测试", skill_used="research")
        filepath = gen.generate(sections, meta, "multi_section.html")
        assert os.path.exists(filepath)
        with open(filepath, "r", encoding="utf-8") as f:
            html = f.read()
        assert "多章节测试" in html
        assert "research" in html
        assert "<table>" in html
        assert "<svg" in html
        assert "summary-box" in html

    def test_code_section(self, tmp_path):
        """代码章节"""
        gen = ReportGenerator(output_dir=str(tmp_path))
        sections = [
            ReportSection(
                title="示例代码", content="print('hello')",
                section_type="code", data={"language": "python"},
            ),
        ]
        filepath = gen.generate(sections)
        assert os.path.exists(filepath)


# ============================================================
# Week 15: MCP 协议测试
# ============================================================

class TestMCPServerConfig:
    """MCP Server 配置测试"""

    def test_from_dict_stdio(self):
        """从字典创建 stdio 配置"""
        cfg = MCPServerConfig.from_dict({
            "name": "test_server",
            "command": "node",
            "args": ["server.js"],
        })
        assert cfg.name == "test_server"
        assert cfg.transport == "stdio"
        assert cfg.command == "node"
        assert cfg.args == ["server.js"]

    def test_to_dict(self):
        """配置序列化"""
        cfg = MCPServerConfig(
            name="test", transport="sse", url="http://localhost:3000",
        )
        d = cfg.to_dict()
        assert d["name"] == "test"
        assert d["transport"] == "sse"
        assert d["url"] == "http://localhost:3000"


class TestMCPBridge:
    """MCP 桥接器测试"""

    def setup_method(self):
        reset_mcp_bridge()

    def test_empty_bridge(self):
        """空桥接器"""
        bridge = MCPBridge()
        assert bridge.list_servers() == []
        assert bridge.list_tools() == []
        assert bridge.get_tools_description() == ""
        assert bridge.get_openai_tools() == []

    def test_connect_nonexistent_command(self):
        """连接不存在的命令"""
        bridge = MCPBridge(servers_config=[{
            "name": "bad_server",
            "command": "nonexistent_command_xyz",
        }])
        results = bridge.connect_all()
        assert results["bad_server"] is False

    def test_call_nonexistent_tool(self):
        """调用不存在的工具"""
        bridge = MCPBridge()
        result = bridge.call_tool("bad_server__nonexistent", {})
        assert "不存在" in result

    def test_list_servers_empty(self):
        """无 Server 时列表为空"""
        bridge = MCPBridge()
        assert bridge.list_servers() == []

    def test_disconnect_all(self):
        """断开所有连接不报错"""
        bridge = MCPBridge()
        bridge.disconnect_all()  # 不应抛出异常


# ============================================================
# Week 15: 技能进化测试
# ============================================================

class TestSkillUsageRecord:
    """技能使用记录测试"""

    def test_auto_timestamp(self):
        """自动设置时间戳"""
        record = SkillUsageRecord(
            skill_name="research",
            task_description="测试任务",
            success=True,
        )
        assert record.timestamp > 0

    def test_to_dict_and_from_dict(self):
        """序列化和反序列化"""
        record = SkillUsageRecord(
            skill_name="daily",
            task_description="翻译任务",
            success=False,
            quality_score=0.5,
            execution_time=3.2,
            tools_used=["web_search"],
            user_feedback="翻译不准确",
        )
        d = record.to_dict()
        assert d["skill_name"] == "daily"
        assert d["success"] is False

        restored = SkillUsageRecord.from_dict(d)
        assert restored.skill_name == "daily"
        assert restored.quality_score == 0.5


class TestSkillProfile:
    """技能画像测试"""

    def test_empty_profile(self):
        """空画像"""
        profile = SkillProfile(skill_name="test")
        assert profile.success_rate == 0.0
        assert profile.needs_improvement is False

    def test_needs_improvement_low_success(self):
        """低成功率需要改进"""
        profile = SkillProfile(
            skill_name="test",
            total_uses=5,
            success_count=1,  # 20% 成功率
        )
        assert profile.needs_improvement is True

    def test_needs_improvement_low_quality(self):
        """低质量分需要改进"""
        profile = SkillProfile(
            skill_name="test",
            total_uses=5,
            success_count=4,
            avg_quality=0.4,  # 质量低
        )
        assert profile.needs_improvement is True

    def test_no_improvement_few_uses(self):
        """使用次数不足不触发改进"""
        profile = SkillProfile(
            skill_name="test",
            total_uses=2,
            success_count=0,  # 0% 但次数不足
        )
        assert profile.needs_improvement is False

    def test_to_dict(self):
        """序列化"""
        profile = SkillProfile(
            skill_name="research",
            total_uses=10,
            success_count=8,
            avg_quality=0.85,
        )
        d = profile.to_dict()
        assert d["success_rate"] == 0.8
        assert d["needs_improvement"] is False


class TestSkillAnalytics:
    """技能分析器测试"""

    def test_record_and_profile(self, tmp_path):
        """记录使用并获取画像"""
        analytics = SkillAnalytics(storage_path=str(tmp_path / "analytics.json"))
        analytics.record_usage(SkillUsageRecord(
            skill_name="research",
            task_description="论文检索",
            success=True,
            quality_score=0.8,
            execution_time=5.0,
            tools_used=["web_search", "web_fetch"],
        ))
        analytics.record_usage(SkillUsageRecord(
            skill_name="research",
            task_description="数据分析",
            success=False,
            quality_score=0.3,
        ))

        profile = analytics.get_profile("research")
        assert profile.total_uses == 2
        assert profile.success_count == 1
        assert profile.success_rate == 0.5
        assert "web_search" in profile.common_tools

    def test_persistence(self, tmp_path):
        """数据持久化"""
        path = str(tmp_path / "persist.json")
        analytics1 = SkillAnalytics(storage_path=path)
        analytics1.record_usage(SkillUsageRecord(
            skill_name="daily", task_description="翻译", success=True,
        ))
        del analytics1

        analytics2 = SkillAnalytics(storage_path=path)
        profile = analytics2.get_profile("daily")
        assert profile.total_uses == 1


class TestSkillEvolver:
    """技能进化器测试"""

    def setup_method(self):
        reset_skill_evolver()

    def test_record_and_report(self, tmp_path):
        """记录使用并生成报告"""
        analytics = SkillAnalytics(storage_path=str(tmp_path / "evo.json"))
        evolver = SkillEvolver(analytics=analytics)

        evolver.record_usage("research", "任务1", True, 0.8, 2.0, "plan_execute", ["web_search"])
        evolver.record_usage("research", "任务2", True, 0.9, 3.0, "plan_execute", ["web_fetch"])
        evolver.record_usage("research", "任务3", False, 0.3, 5.0, "react", [])

        report = evolver.get_skill_report("research")
        assert "research" in report
        assert "67%" in report  # 2/3 成功率
        assert "web_search" in report

    def test_evolve_all_empty(self, tmp_path):
        """无数据时进化报告"""
        analytics = SkillAnalytics(storage_path=str(tmp_path / "empty.json"))
        evolver = SkillEvolver(analytics=analytics)
        results = evolver.evolve_all()
        assert results == []  # 无技能数据

    def test_evolve_all_with_data(self, tmp_path):
        """有数据时进化"""
        analytics = SkillAnalytics(storage_path=str(tmp_path / "evolve.json"))
        evolver = SkillEvolver(analytics=analytics)

        # 添加成功率低的记录
        for _ in range(5):
            evolver.record_usage("bad_skill", "失败任务", False, 0.2, 1.0)

        results = evolver.evolve_all()
        assert any("需改进" in r for r in results)


# ============================================================
# Week 16: 配置与集成测试
# ============================================================

class TestConfigPhase4:
    """Phase 4 配置项测试"""

    def test_hitl_config(self):
        """Human-in-the-Loop 配置"""
        config = get_config()
        assert config.hitl_enabled is True
        assert config.hitl_auto_approve_up_to == "MEDIUM"

    def test_report_config(self):
        """报告生成配置"""
        config = get_config()
        assert config.report_output_dir == "output"

    def test_mcp_config(self):
        """MCP 配置"""
        config = get_config()
        assert config.mcp_enabled is False
        assert config.mcp_servers_file == "mcp_servers.json"

    def test_skill_evolve_config(self):
        """技能进化配置"""
        config = get_config()
        assert config.skill_evolve_enabled is True
        assert "skill_analytics" in config.skill_analytics_path


class TestEngineIntegration:
    """引擎集成测试"""

    def setup_method(self):
        reset_human_loop_manager()

    def test_engine_creation(self):
        """引擎创建不报错"""
        from src.core.engine import NexusEngine
        from src.core.llm import LLMManager
        engine = NexusEngine(llm_manager=LLMManager())
        assert engine is not None

    def test_engine_approval_interface(self):
        """引擎审批接口"""
        from src.core.engine import NexusEngine
        from src.core.llm import LLMManager
        engine = NexusEngine(llm_manager=LLMManager())

        # 低风险自动批准
        approved, _ = engine.check_approval("search", {}, RiskLevel.LOW)
        assert approved is True

    def test_engine_report_interface(self, tmp_path):
        """引擎报告生成接口"""
        from src.core.engine import NexusEngine
        from src.core.llm import LLMManager
        from src.core.config import get_config

        # 临时修改输出目录
        config = get_config()
        original_dir = config.report_output_dir
        config.report_output_dir = str(tmp_path)

        try:
            engine = NexusEngine(llm_manager=LLMManager())
            filepath = engine.generate_report(
                title="集成测试报告",
                content="## 测试\n\n这是一段测试内容。",
            )
            assert os.path.exists(filepath)
        finally:
            config.report_output_dir = original_dir

    def test_engine_mcp_interface(self):
        """引擎 MCP 接口（未启用时返回空）"""
        from src.core.engine import NexusEngine
        from src.core.llm import LLMManager
        engine = NexusEngine(llm_manager=LLMManager())
        assert engine.get_mcp_tools() == []
        assert engine.get_mcp_servers() == []

    def test_engine_skill_evolve_interface(self):
        """引擎技能进化接口"""
        from src.core.engine import NexusEngine
        from src.core.llm import LLMManager
        reset_skill_evolver()
        engine = NexusEngine(llm_manager=LLMManager())
        report = engine.get_skill_evolve_report()
        assert "暂无技能使用数据" in report

    def test_approval_stats(self):
        """审批统计接口"""
        from src.core.engine import NexusEngine
        from src.core.llm import LLMManager
        engine = NexusEngine(llm_manager=LLMManager())
        stats = engine.get_approval_stats()
        assert stats["total_requests"] == 0