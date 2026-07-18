"""NexusAgent 单元测试：配置、状态、LLM 封装、工具注册、输出解析"""

import json
import os
import sys
import tempfile

import pytest

# 将项目根目录加入 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ==================== 配置管理测试 ====================

class TestConfig:
    """配置管理模块测试"""

    def test_default_config_loads(self):
        """测试默认配置能正常加载"""
        from src.core.config import AgentConfig
        config = AgentConfig()
        assert config.log_level in ("DEBUG", "INFO", "WARNING", "ERROR")
        assert config.max_react_rounds > 0
        assert config.agent_timeout_seconds > 0

    def test_deepseek_config_fields(self):
        """测试 DeepSeek 配置字段完整"""
        from src.core.config import AgentConfig
        config = AgentConfig()
        assert config.deepseek.base_url == "https://api.deepseek.com"
        assert config.deepseek.model == "deepseek-chat"

    def test_qwen_config_fields(self):
        """测试通义千问配置字段完整"""
        from src.core.config import AgentConfig
        config = AgentConfig()
        assert "dashscope" in config.qwen.base_url
        assert config.qwen.model == "qwen-turbo"

    def test_get_default_llm_no_key_raises(self):
        """测试无 API Key 时抛出异常"""
        from src.core.config import AgentConfig
        config = AgentConfig()
        config.deepseek.api_key = ""
        config.siliconflow.api_key = ""
        with pytest.raises(ValueError, match="未配置任何可用的 LLM"):
            config.get_default_llm()


# ==================== 状态定义测试 ====================

class TestAgentState:
    """AgentState 测试"""

    def test_default_values(self):
        """测试默认值正确"""
        from src.core.state import AgentState
        state = AgentState()
        assert state.user_input == ""
        assert state.thought == ""
        assert state.action == ""
        assert state.final_answer == ""
        assert state.round_count == 0
        assert state.is_finished is False

    def test_to_dict(self):
        """测试序列化"""
        from src.core.state import AgentState
        state = AgentState(user_input="hello", round_count=3)
        d = state.to_dict()
        assert d["user_input"] == "hello"
        assert d["round_count"] == 3
        assert d["is_finished"] is False

    def test_trace_log(self):
        """测试追踪日志"""
        from src.core.state import AgentState
        state = AgentState(
            thought="需要搜索信息",
            action="web_search",
            action_input=json.dumps({"query": "test"}),
            observation="找到 3 条结果",
            round_count=1,
        )
        log = state.to_trace_log()
        assert log["round"] == 1
        assert log["action"] == "web_search"
        assert "query" in log["action_input"]


# ==================== 工具注册测试 ====================

class TestToolRegistry:
    """工具注册中心测试"""

    def test_register_and_get(self):
        """测试注册和获取"""
        from src.tools.base import ToolRegistry, BaseTool

        class DummyTool(BaseTool):
            @property
            def name(self): return "dummy"
            @property
            def description(self): return "测试工具"
            @property
            def parameters(self): return {"type": "object", "properties": {}}
            def execute(self, **kwargs): return "ok"

        registry = ToolRegistry()
        registry.register(DummyTool())
        assert registry.get("dummy") is not None
        assert len(registry.list_tools()) == 1

    def test_call_tool(self):
        """测试调用工具"""
        from src.tools.base import ToolRegistry, BaseTool

        class EchoTool(BaseTool):
            @property
            def name(self): return "echo"
            @property
            def description(self): return "回显工具"
            @property
            def parameters(self):
                return {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                }
            def execute(self, text, **kwargs): return f"Echo: {text}"

        registry = ToolRegistry()
        registry.register(EchoTool())
        result = registry.call("echo", text="hello")
        assert result == "Echo: hello"

    def test_call_nonexistent_tool(self):
        """测试调用不存在的工具"""
        from src.tools.base import ToolRegistry
        registry = ToolRegistry()
        with pytest.raises(ValueError, match="未注册"):
            registry.call("nonexistent")

    def test_openai_tools_format(self):
        """测试 OpenAI 工具格式输出"""
        from src.tools.base import ToolRegistry, BaseTool

        class SimpleTool(BaseTool):
            @property
            def name(self): return "simple"
            @property
            def description(self): return "简单工具"
            @property
            def parameters(self):
                return {"type": "object", "properties": {"x": {"type": "integer"}}}
            def execute(self, **kwargs): return ""

        registry = ToolRegistry()
        registry.register(SimpleTool())
        tools = registry.get_openai_tools()
        assert len(tools) == 1
        assert tools[0]["type"] == "function"
        assert tools[0]["function"]["name"] == "simple"


# ==================== 文件工具测试 ====================

class TestFileTools:
    """文件读写工具测试"""

    def test_write_and_read(self, tmp_path):
        """测试写入后读取"""
        from src.tools.file_tools import FileWriteTool, FileReadTool

        write_tool = FileWriteTool()
        read_tool = FileReadTool()

        file_path = str(tmp_path / "test.txt")
        write_result = write_tool.execute(file_path=file_path, content="Hello NexusAgent")
        assert "成功" in write_result

        read_result = read_tool.execute(file_path=file_path)
        assert read_result == "Hello NexusAgent"

    def test_read_nonexistent(self):
        """测试读取不存在的文件"""
        from src.tools.file_tools import FileReadTool
        tool = FileReadTool()
        result = tool.execute(file_path="/nonexistent/file.txt")
        assert "不存在" in result

    def test_path_traversal_blocked(self):
        """测试路径遍历攻击被阻止"""
        from src.tools.file_tools import FileReadTool
        tool = FileReadTool()
        result = tool.execute(file_path="/etc/../../etc/passwd")
        assert "不允许" in result


# ==================== 输出解析测试 ====================

class TestReActParser:
    """ReAct 输出解析测试"""

    def test_parse_final_answer(self):
        """测试解析 Final Answer 格式"""
        from src.core.parser import parse_react_text
        text = "Thought: 用户问了一个简单问题\nFinal Answer: 北京是中国的首都。"
        result = parse_react_text(text)
        assert result.is_final is True
        assert result.final_answer == "北京是中国的首都。"
        assert result.thought == "用户问了一个简单问题"

    def test_parse_action_with_json_input(self):
        """测试解析 Action + JSON Action Input"""
        from src.core.parser import parse_react_text
        text = 'Thought: 需要搜索\nAction: web_search\nAction Input: {"query": "AI Agent 2026"}'
        result = parse_react_text(text)
        assert result.is_final is False
        assert result.action is not None
        assert result.action.action_name == "web_search"
        assert result.action.action_input == {"query": "AI Agent 2026"}

    def test_parse_action_with_plain_input(self):
        """测试解析 Action + 纯文本 Action Input"""
        from src.core.parser import parse_react_text
        text = "Thought: 需要读取文件\nAction: file_read\nAction Input: /path/to/file.txt"
        result = parse_react_text(text)
        assert result.action is not None
        assert result.action.action_name == "file_read"
        assert result.action.action_input == {"input": "/path/to/file.txt"}

    def test_parse_function_call(self):
        """测试解析 Function Calling 响应"""
        from src.core.parser import parse_function_call
        tool_calls = [{
            "id": "call_123",
            "type": "function",
            "function": {
                "name": "web_search",
                "arguments": '{"query": "test", "max_results": 3}',
            }
        }]
        result = parse_function_call(tool_calls)
        assert result.action is not None
        assert result.action.action_name == "web_search"
        assert result.action.action_input == {"query": "test", "max_results": 3}

    def test_parse_function_call_empty(self):
        """测试空的 Function Calling 列表"""
        from src.core.parser import parse_function_call
        result = parse_function_call([])
        assert result.is_final is True

    def test_parse_empty_text(self):
        """测试空文本"""
        from src.core.parser import parse_react_text
        result = parse_react_text("")
        assert result.is_final is False
        assert result.action is None


# ==================== Web 工具测试（模拟） ====================

class TestWebTools:
    """Web 工具测试"""

    def test_web_fetch_invalid_url(self):
        """测试无效 URL"""
        from src.tools.web_tools import WebFetchTool
        tool = WebFetchTool()
        result = tool.execute(url="not-a-url")
        assert "无效" in result

    def test_web_search_params(self):
        """测试搜索工具参数定义"""
        from src.tools.web_tools import WebSearchTool
        tool = WebSearchTool()
        assert tool.name == "web_search"
        params = tool.parameters
        assert "query" in params["properties"]
        assert params["properties"]["query"]["type"] == "string"

    def test_web_fetch_params(self):
        """测试抓取工具参数定义"""
        from src.tools.web_tools import WebFetchTool
        tool = WebFetchTool()
        assert tool.name == "web_fetch"
        assert "url" in tool.parameters["properties"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])