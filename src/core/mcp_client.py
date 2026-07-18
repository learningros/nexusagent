"""
MCP（Model Context Protocol）客户端模块。

实现 MCP 协议的客户端，使 NexusAgent 能够连接外部 MCP Server，
动态发现和调用外部工具，扩展 Agent 能力。
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class MCPToolDefinition:
    """从 MCP Server 获取的工具定义"""
    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=dict)
    server_name: str = ""  # 来源 MCP Server 名称


@dataclass
class MCPServerConfig:
    """
    MCP Server 配置。

    支持两种启动方式：
    - stdio: 通过子进程启动（本地命令）
    - sse: 连接远程 HTTP/SSE 端点
    """
    name: str
    transport: str = "stdio"  # "stdio" 或 "sse"
    command: str = ""          # stdio 模式下的启动命令
    args: list[str] = field(default_factory=list)  # 命令参数
    env: dict[str, str] = field(default_factory=dict)  # 环境变量
    url: str = ""              # sse 模式下的远程 URL

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "transport": self.transport,
            "command": self.command,
            "args": self.args,
            "env": self.env,
            "url": self.url,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MCPServerConfig":
        return cls(
            name=data["name"],
            transport=data.get("transport", "stdio"),
            command=data.get("command", ""),
            args=data.get("args", []),
            env=data.get("env", {}),
            url=data.get("url", ""),
        )


class MCPServerClient:
    """
    单个 MCP Server 的客户端。

    管理 Server 进程的生命周期和通信。
    通过 JSON-RPC 2.0 over stdio 与 Server 交互。
    """

    def __init__(self, config: MCPServerConfig):
        self._config = config
        self._process: Optional[subprocess.Popen] = None
        self._tools: list[MCPToolDefinition] = []
        self._is_connected = False
        self._request_id = 0

    @property
    def name(self) -> str:
        return self._config.name

    @property
    def is_connected(self) -> bool:
        return self._is_connected and self._process is not None

    def connect(self) -> bool:
        """
        连接到 MCP Server。

        stdio 模式下启动子进程并发送 initialize 请求。
        """
        if self._config.transport == "stdio":
            return self._connect_stdio()
        elif self._config.transport == "sse":
            logger.warning("SSE 传输模式暂未实现: %s", self._config.name)
            return False
        else:
            logger.error("不支持的传输模式: %s", self._config.transport)
            return False

    def _connect_stdio(self) -> bool:
        """通过 stdio 连接 MCP Server"""
        if not self._config.command:
            logger.error("stdio 模式需要配置 command")
            return False

        try:
            # 启动子进程
            cmd = [self._config.command] + self._config.args
            env = None
            if self._config.env:
                import os
                env = {**os.environ, **self._config.env}

            self._process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                text=True,
                bufsize=1,
            )

            # 发送 initialize 请求
            response = self._send_request("initialize", {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {
                    "name": "NexusAgent",
                    "version": "1.0.0",
                },
            })

            if response and "result" in response:
                # 发送 initialized 通知
                self._send_notification("notifications/initialized", {})
                self._is_connected = True

                # 发现工具
                self._discover_tools()

                logger.info(
                    "MCP Server 已连接: %s (工具数: %d)",
                    self.name, len(self._tools),
                )
                return True
            else:
                logger.error("MCP Server 初始化失败: %s", self.name)
                self.disconnect()
                return False

        except FileNotFoundError:
            logger.error("MCP Server 命令不存在: %s", self._config.command)
            return False
        except Exception as e:
            logger.error("MCP Server 连接异常: %s - %s", self.name, e)
            return False

    def _send_request(self, method: str, params: dict) -> Optional[dict]:
        """
        发送 JSON-RPC 请求并等待响应。

        Args:
            method: RPC 方法名
            params: 请求参数

        Returns:
            响应的 result 字段内容，失败返回 None
        """
        if not self._process or not self._process.stdin:
            return None

        self._request_id += 1
        request = {
            "jsonrpc": "2.0",
            "id": self._request_id,
            "method": method,
            "params": params,
        }

        try:
            # 写入请求
            self._process.stdin.write(json.dumps(request) + "\n")
            self._process.stdin.flush()

            # 读取响应（带超时）
            response_line = self._read_response(timeout=5)
            if response_line:
                response = json.loads(response_line)
                if "error" in response:
                    logger.error(
                        "MCP RPC 错误 [%s]: %s",
                        method, response["error"],
                    )
                    return None
                return response.get("result")
        except Exception as e:
            logger.error("MCP 请求异常: %s - %s", method, e)

        return None

    def _send_notification(self, method: str, params: dict) -> None:
        """发送 JSON-RPC 通知（无需响应）"""
        if not self._process or not self._process.stdin:
            return

        notification = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        }
        try:
            self._process.stdin.write(json.dumps(notification) + "\n")
            self._process.stdin.flush()
        except Exception as e:
            logger.error("MCP 通知发送失败: %s", e)

    def _read_response(self, timeout: int = 5) -> Optional[str]:
        """读取一行响应，带超时"""
        if not self._process or not self._process.stdout:
            return None

        start = time.time()
        while time.time() - start < timeout:
            try:
                line = self._process.stdout.readline()
                if line and line.strip():
                    return line.strip()
            except Exception:
                break
            time.sleep(0.1)

        return None

    def _discover_tools(self) -> None:
        """发现 MCP Server 提供的所有工具"""
        result = self._send_request("tools/list", {})
        if not result or "tools" not in result:
            return

        self._tools = []
        for tool_data in result["tools"]:
            tool_def = MCPToolDefinition(
                name=tool_data.get("name", ""),
                description=tool_data.get("description", ""),
                input_schema=tool_data.get("inputSchema", {}),
                server_name=self.name,
            )
            self._tools.append(tool_def)
            logger.debug("发现 MCP 工具: %s (%s)", tool_def.name, self.name)

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """
        调用 MCP Server 上的工具。

        Args:
            tool_name: 工具名称
            arguments: 工具参数

        Returns:
            工具执行结果文本
        """
        if not self.is_connected:
            return f"错误: MCP Server '{self.name}' 未连接"

        result = self._send_request("tools/call", {
            "name": tool_name,
            "arguments": arguments,
        })

        if not result:
            return f"错误: MCP 工具 '{tool_name}' 调用失败"

        # 提取文本内容
        if "content" in result:
            texts = []
            for item in result["content"]:
                if item.get("type") == "text":
                    texts.append(item["text"])
            return "\n".join(texts) if texts else json.dumps(result, ensure_ascii=False)

        return json.dumps(result, ensure_ascii=False)

    def get_tools(self) -> list[MCPToolDefinition]:
        """获取此 Server 提供的所有工具定义"""
        return self._tools

    def disconnect(self) -> None:
        """断开连接并终止子进程"""
        if self._process:
            try:
                self._send_notification("exit", {})
                self._process.terminate()
                self._process.wait(timeout=3)
            except Exception:
                try:
                    self._process.kill()
                except Exception:
                    pass
            self._process = None
        self._is_connected = False
        self._tools = []
        logger.info("MCP Server 已断开: %s", self.name)


class MCPBridge:
    """
    MCP 桥接器。

    管理多个 MCP Server 连接，将 MCP 工具暴露为
    NexusAgent 原生工具格式（OpenAI Function Calling 兼容）。
    """

    def __init__(self, servers_config: Optional[list[dict[str, Any]]] = None):
        """
        初始化 MCP 桥接器。

        Args:
            servers_config: MCP Server 配置列表。
                格式: [{"name": "...", "command": "...", "args": [...]}]
        """
        self._servers: dict[str, MCPServerClient] = {}
        self._all_tools: dict[str, MCPToolDefinition] = {}

        # 加载配置
        if servers_config:
            for cfg_data in servers_config:
                cfg = MCPServerConfig.from_dict(cfg_data)
                self._servers[cfg.name] = MCPServerClient(cfg)

        logger.info("MCPBridge 初始化: %d 个 Server 配置", len(self._servers))

    def connect_all(self) -> dict[str, bool]:
        """
        连接所有配置的 MCP Server。

        Returns:
            {server_name: connected} 的映射
        """
        results = {}
        for name, client in self._servers.items():
            connected = client.connect()
            results[name] = connected
            if connected:
                # 注册工具
                for tool in client.get_tools():
                    # 使用 server_name/tool_name 作为唯一标识避免冲突
                    unique_name = f"{name}__{tool.name}"
                    self._all_tools[unique_name] = tool

        total_tools = len(self._all_tools)
        connected_servers = sum(1 for v in results.values() if v)
        logger.info(
            "MCP 连接完成: %d/%d 个 Server, %d 个工具",
            connected_servers, len(self._servers), total_tools,
        )
        return results

    def connect_server(self, config: MCPServerConfig) -> bool:
        """
        动态连接一个 MCP Server。

        Args:
            config: Server 配置

        Returns:
            是否连接成功
        """
        client = MCPServerClient(config)
        self._servers[config.name] = client

        if client.connect():
            for tool in client.get_tools():
                unique_name = f"{config.name}__{tool.name}"
                self._all_tools[unique_name] = tool
            return True
        return False

    def call_tool(self, unique_name: str, arguments: dict[str, Any]) -> str:
        """
        调用 MCP 工具。

        Args:
            unique_name: 工具唯一名称（server__tool 格式）
            arguments: 工具参数

        Returns:
            执行结果
        """
        tool_def = self._all_tools.get(unique_name)
        if not tool_def:
            available = ", ".join(self._all_tools.keys())
            return f"错误: MCP 工具 '{unique_name}' 不存在。可用工具: {available}"

        client = self._servers.get(tool_def.server_name)
        if not client or not client.is_connected:
            return f"错误: MCP Server '{tool_def.server_name}' 未连接"

        return client.call_tool(tool_def.name, arguments)

    def get_openai_tools(self) -> list[dict[str, Any]]:
        """
        获取所有 MCP 工具的 OpenAI Function Calling 格式定义。

        用于注入到 LLM 的 tools 参数中。
        """
        result = []
        for unique_name, tool in self._all_tools.items():
            result.append({
                "type": "function",
                "function": {
                    "name": unique_name,
                    "description": f"[MCP:{tool.server_name}] {tool.description}",
                    "parameters": tool.input_schema or {
                        "type": "object",
                        "properties": {},
                    },
                },
            })
        return result

    def get_tools_description(self) -> str:
        """获取所有 MCP 工具的描述文本"""
        if not self._all_tools:
            return ""
        lines = ["## MCP 外部工具"]
        for unique_name, tool in self._all_tools.items():
            lines.append(f"- {unique_name}: {tool.description}")
        return "\n".join(lines)

    def list_servers(self) -> list[dict[str, Any]]:
        """列出所有 MCP Server 的状态"""
        return [
            {
                "name": name,
                "connected": client.is_connected,
                "tools_count": len(client.get_tools()),
            }
            for name, client in self._servers.items()
        ]

    def list_tools(self) -> list[dict[str, str]]:
        """列出所有 MCP 工具"""
        return [
            {
                "name": unique_name,
                "description": tool.description,
                "server": tool.server_name,
            }
            for unique_name, tool in self._all_tools.items()
        ]

    def disconnect_all(self) -> None:
        """断开所有 MCP Server 连接"""
        for client in self._servers.values():
            client.disconnect()
        self._all_tools.clear()
        logger.info("所有 MCP Server 已断开")


# 全局 MCP 桥接器单例
_mcp_bridge: Optional[MCPBridge] = None


def get_mcp_bridge() -> MCPBridge:
    """获取全局 MCP 桥接器单例"""
    global _mcp_bridge
    if _mcp_bridge is None:
        _mcp_bridge = MCPBridge()
    return _mcp_bridge


def reset_mcp_bridge() -> None:
    """重置全局单例（用于测试）"""
    global _mcp_bridge
    if _mcp_bridge:
        _mcp_bridge.disconnect_all()
    _mcp_bridge = None