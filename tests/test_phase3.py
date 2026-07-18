"""NexusAgent Phase 3 测试：记忆系统、技能框架、Reflection、安全沙箱"""

import json
import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ==================== 记忆系统测试 ====================

class TestShortTermMemory:
    """STM 短期记忆测试"""

    def test_add_and_get_recent(self):
        """测试添加和获取最近记忆"""
        from src.core.memory import ShortTermMemory
        stm = ShortTermMemory(max_rounds=3)
        stm.add("你好", source="user")
        stm.add("你好！有什么可以帮你的？", source="agent")
        assert len(stm) == 2
        recent = stm.get_recent(2)
        assert len(recent) == 2

    def test_fifo_eviction(self):
        """测试 FIFO 淘汰"""
        from src.core.memory import ShortTermMemory
        stm = ShortTermMemory(max_rounds=2)
        stm.add("第一条")
        stm.add("第二条")
        stm.add("第三条")  # 应淘汰第一条
        recent = stm.get_recent(3)
        assert len(recent) == 2
        assert "第一条" not in [e.content for e in recent]

    def test_get_context_text(self):
        """测试上下文文本生成"""
        from src.core.memory import ShortTermMemory
        stm = ShortTermMemory()
        stm.add("今天天气如何？", source="user")
        stm.add("今天晴天", source="agent")
        text = stm.get_context_text()
        assert "近期对话历史" in text
        assert "今天天气" in text

    def test_clear(self):
        """测试清空"""
        from src.core.memory import ShortTermMemory
        stm = ShortTermMemory()
        stm.add("测试")
        stm.clear()
        assert len(stm) == 0


class TestMediumTermMemory:
    """MTM 中期记忆测试"""

    def test_add_and_get(self, tmp_path):
        """测试添加和获取"""
        from src.core.memory import MediumTermMemory
        path = str(tmp_path / "mtm.json")
        mtm = MediumTermMemory(storage_path=path)
        mtm.add("关于AI的研究结果", topic="ai_research")
        entries = mtm.get_by_topic("ai_research")
        assert len(entries) == 1
        assert "AI" in entries[0].content

    def test_search(self, tmp_path):
        """测试关键词搜索"""
        from src.core.memory import MediumTermMemory
        path = str(tmp_path / "mtm.json")
        mtm = MediumTermMemory(storage_path=path)
        mtm.add("DeepSeek Function Calling 很强", topic="llm")
        mtm.add("Qwen3 永久免费", topic="llm")
        results = mtm.search("DeepSeek")
        assert len(results) == 1

    def test_persistence(self, tmp_path):
        """测试持久化"""
        from src.core.memory import MediumTermMemory
        path = str(tmp_path / "mtm.json")
        mtm1 = MediumTermMemory(storage_path=path)
        mtm1.add("持久化测试", topic="test")

        mtm2 = MediumTermMemory(storage_path=path)
        entries = mtm2.get_by_topic("test")
        assert len(entries) == 1

    def test_limit_per_topic(self, tmp_path):
        """测试每个 topic 的条目上限"""
        from src.core.memory import MediumTermMemory
        path = str(tmp_path / "mtm.json")
        mtm = MediumTermMemory(storage_path=path)
        for i in range(25):
            mtm.add(f"条目{i}", topic="test")
        entries = mtm.get_by_topic("test")
        assert len(entries) == 20  # 上限 20


class TestLongTermMemory:
    """LTM 长期记忆测试"""

    def test_profile(self, tmp_path):
        """测试用户画像"""
        from src.core.memory import LongTermMemory
        path = str(tmp_path / "ltm.json")
        ltm = LongTermMemory(storage_path=path)
        ltm.set_profile("name", "张三")
        ltm.set_profile("preference", "简洁风格")
        assert ltm.get_profile("name") == "张三"
        assert ltm.get_profile("preference") == "简洁风格"

    def test_experience(self, tmp_path):
        """测试经验记录"""
        from src.core.memory import LongTermMemory
        path = str(tmp_path / "ltm.json")
        ltm = LongTermMemory(storage_path=path)
        ltm.add_experience("用户喜欢 Markdown 格式")
        ltm.add_experience("用户偏好短回答")
        experiences = ltm.get_relevant_experiences("Markdown")
        assert len(experiences) == 1

    def test_persistence(self, tmp_path):
        """测试持久化"""
        from src.core.memory import LongTermMemory
        path = str(tmp_path / "ltm.json")
        ltm1 = LongTermMemory(storage_path=path)
        ltm1.set_profile("key", "value")

        ltm2 = LongTermMemory(storage_path=path)
        assert ltm2.get_profile("key") == "value"


class TestMemoryManager:
    """MemoryManager 统一管理测试"""

    def test_build_context(self):
        """测试上下文构建"""
        from src.core.memory import MemoryManager
        mm = MemoryManager()
        mm.add_to_stm("用户输入", source="user")
        context = mm.build_context()
        assert "用户输入" in context

    def test_record_interaction(self, tmp_path):
        """测试交互记录（使用临时路径避免数据累积）"""
        from src.core.memory import MemoryManager, MediumTermMemory
        # 使用独立的 MTM 实例，避免全局持久化干扰
        mm = MemoryManager()
        mtm_path = str(tmp_path / "test_mtm.json")
        mm._mtm = MediumTermMemory(storage_path=mtm_path)
        mm.record_interaction("你好", "你好！", topic="daily")
        assert len(mm._stm) == 2
        entries = mm._mtm.get_by_topic("daily")
        assert len(entries) == 1


# ==================== 技能框架测试 ====================

class TestSkill:
    """Skill 定义测试"""

    def test_from_dict(self):
        """测试从字典反序列化"""
        from src.core.skills import Skill
        data = {
            "name": "research",
            "display_name": "科研",
            "description": "学术研究",
            "system_prompt": "你是一个科研助手",
            "tools": ["web_search"],
            "memory_domain": "research_kb",
            "output_format": "Markdown",
            "reasoning_mode": "plan_execute",
        }
        skill = Skill.from_dict(data)
        assert skill.name == "research"
        assert skill.display_name == "科研"
        assert skill.memory_domain == "research_kb"

    def test_to_dict(self):
        """测试序列化"""
        from src.core.skills import Skill
        skill = Skill(name="test", display_name="测试")
        d = skill.to_dict()
        assert d["name"] == "test"
        assert d["display_name"] == "测试"


class TestSkillLoader:
    """SkillLoader 测试"""

    def test_load_from_dir(self, tmp_path):
        """测试从目录加载技能"""
        from src.core.skills import SkillLoader
        skill_file = tmp_path / "research.json"
        skill_file.write_text(json.dumps({
            "name": "research",
            "display_name": "科研",
            "description": "学术研究",
            "system_prompt": "科研助手",
            "tools": ["web_search"],
            "memory_domain": "research_kb",
            "reasoning_mode": "plan_execute",
        }), encoding="utf-8")

        loader = SkillLoader(skills_dir=str(tmp_path))
        skills = loader.load_all()
        assert len(skills) == 1
        assert "research" in skills

    def test_load_nonexistent_dir(self):
        """测试不存在的目录"""
        from src.core.skills import SkillLoader
        loader = SkillLoader(skills_dir="/nonexistent/path")
        skills = loader.load_all()
        assert len(skills) == 0


class TestSkillRouter:
    """SkillRouter 测试"""

    def test_switch_skill(self):
        """测试切换技能"""
        from src.core.skills import SkillRouter, build_default_skills
        skills = build_default_skills()
        router = SkillRouter(skills)
        success = router.switch("research")
        assert success is True
        assert router.get_current().name == "research"

    def test_switch_nonexistent(self):
        """测试切换不存在的技能"""
        from src.core.skills import SkillRouter, build_default_skills
        router = SkillRouter(build_default_skills())
        success = router.switch("nonexistent")
        assert success is False

    def test_auto_detect(self):
        """测试自动检测"""
        from src.core.skills import SkillRouter, build_default_skills
        router = SkillRouter(build_default_skills())
        skill = router.auto_detect("帮我调研一下 AI Agent")
        assert skill is not None
        assert skill.name == "research"

    def test_auto_detect_daily(self):
        """测试日常技能自动检测"""
        from src.core.skills import SkillRouter, build_default_skills
        router = SkillRouter(build_default_skills())
        skill = router.auto_detect("今天天气怎么样")
        assert skill is not None
        assert skill.name == "daily"

    def test_list_available(self):
        """测试列出技能"""
        from src.core.skills import SkillRouter, build_default_skills
        router = SkillRouter(build_default_skills())
        available = router.list_available()
        assert len(available) == 4


class TestBuildDefaultSkills:
    """内置默认技能测试"""

    def test_all_skills_present(self):
        """测试四个默认技能都存在"""
        from src.core.skills import build_default_skills
        skills = build_default_skills()
        assert set(skills.keys()) == {"research", "daily", "task", "report"}

    def test_research_skill(self):
        """测试科研技能配置"""
        from src.core.skills import build_default_skills
        skills = build_default_skills()
        research = skills["research"]
        assert research.reasoning_mode == "plan_execute"
        assert "web_search" in research.tools

    def test_daily_skill(self):
        """测试日常技能配置"""
        from src.core.skills import build_default_skills
        skills = build_default_skills()
        daily = skills["daily"]
        assert daily.reasoning_mode == "react"


# ==================== Reflection 测试 ====================

class TestReflection:
    """Reflection 质量自检测试"""

    def test_quality_score(self):
        """测试质量评分数据结构"""
        from src.core.reflection import QualityScore
        score = QualityScore(
            accuracy=0.8, completeness=0.9, format_quality=0.7,
            overall=0.8, issues=["小问题"], suggestions=["改进建议"],
        )
        assert score.overall == 0.8
        assert len(score.issues) == 1

    def test_evaluator_parse(self):
        """测试评估结果解析"""
        from src.core.reflection import Evaluator
        evaluator = Evaluator()
        text = '''```json
{"accuracy": 0.9, "completeness": 0.8, "format_quality": 0.7, "overall": 0.8, "issues": [], "suggestions": []}
```'''
        score = evaluator._parse_evaluation(text)
        assert score.overall == 0.8

    def test_evaluator_parse_invalid(self):
        """测试无效响应回退"""
        from src.core.reflection import Evaluator
        evaluator = Evaluator()
        score = evaluator._parse_evaluation("not json")
        assert score.overall == 0.5  # 默认值

    def test_reflection_disabled(self):
        """测试禁用 Reflection"""
        from src.core.reflection import ReflectionEngine
        engine = ReflectionEngine()
        engine._config.reflection_enabled = False
        result = engine.reflect("output", "task")
        assert result == "output"


# ==================== 沙箱测试 ====================

class TestDockerSandbox:
    """Docker 沙箱测试"""

    def test_docker_available_false(self):
        """测试 Docker 不可用时返回错误"""
        from src.tools.sandbox import DockerSandbox
        sandbox = DockerSandbox()
        result = sandbox.execute_code("print(1)")
        assert "Docker 不可用" in result

    def test_python_sandbox_tool(self):
        """测试 PythonSandboxTool 参数定义"""
        from src.tools.sandbox import PythonSandboxTool
        tool = PythonSandboxTool()
        assert tool.name == "python_sandbox"
        assert "code" in tool.parameters["properties"]

    def test_terminal_sandbox_tool(self):
        """测试 TerminalSandboxTool 参数定义"""
        from src.tools.sandbox import TerminalSandboxTool
        tool = TerminalSandboxTool()
        assert tool.name == "terminal_sandbox"
        assert "command" in tool.parameters["properties"]


# ==================== 配置增强测试 ====================

class TestConfigPhase3:
    """Phase 3 新增配置测试"""

    def test_memory_paths(self):
        """测试记忆存储路径配置"""
        from src.core.config import AgentConfig
        config = AgentConfig()
        assert config.mtm_storage_path == "data/mtm.json"
        assert config.ltm_storage_path == "data/ltm.json"

    def test_reflection_config(self):
        """测试 Reflection 配置"""
        from src.core.config import AgentConfig
        config = AgentConfig()
        assert config.reflection_enabled is True
        assert config.reflection_max_iterations == 3
        assert config.reflection_quality_threshold == 0.7

    def test_docker_config(self):
        """测试 Docker 配置"""
        from src.core.config import AgentConfig
        config = AgentConfig()
        assert config.docker_enabled is False
        assert config.docker_cpu_limit == 1.0

    def test_skills_dir(self):
        """测试技能目录配置"""
        from src.core.config import AgentConfig
        config = AgentConfig()
        assert config.skills_dir == "skills"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
