"""
NexusAgent Web 服务端。
提供 REST API + WebSocket 实时对话。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Optional

from fastapi import (
    FastAPI,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.core.engine import NexusEngine
from src.core.router import ExecutionMode
from src.tools.base import get_tool_registry
from src.tools.file_tools import FileReadTool, FileWriteTool
from src.tools.web_tools import WebSearchTool, WebFetchTool
from src.tools.sandbox import PythonSandboxTool, TerminalSandboxTool

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 请求/响应模型
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    """对话请求体"""
    message: str


class SkillSwitchRequest(BaseModel):
    """技能切换请求体"""
    name: str


class ReportRequest(BaseModel):
    """报告生成请求体"""
    title: str
    content: str


# ---------------------------------------------------------------------------
# 引擎初始化（与 CLI 保持一致）
# ---------------------------------------------------------------------------

def _create_engine() -> NexusEngine:
    """
    创建并返回 NexusEngine 实例，注册所有默认工具。
    与 CLI main.py 中的初始化逻辑保持一致。
    """
    registry = get_tool_registry()
    registry.register(FileReadTool())
    registry.register(FileWriteTool())
    registry.register(WebSearchTool())
    registry.register(WebFetchTool())
    registry.register(PythonSandboxTool())
    registry.register(TerminalSandboxTool())
    engine = NexusEngine(tool_registry=registry)
    return engine


# 全局引擎实例
engine = _create_engine()

# ---------------------------------------------------------------------------
# WebSocket 连接管理
# ---------------------------------------------------------------------------

# 存储活跃的 WebSocket 连接，用于推送审批通知等
_active_ws_connections: list[WebSocket] = []


async def _broadcast_to_ws(message: dict) -> None:
    """向所有活跃的 WebSocket 连接广播消息"""
    dead_connections = []
    for ws in _active_ws_connections:
        try:
            await ws.send_json(message)
        except Exception:
            dead_connections.append(ws)
    for ws in dead_connections:
        _active_ws_connections.remove(ws)


# ---------------------------------------------------------------------------
# FastAPI 应用
# ---------------------------------------------------------------------------

app = FastAPI(
    title="NexusAgent Web",
    description="NexusAgent 个人知识工作智能体 Web 接口",
    version="1.0.0",
)

# CORS — 开发模式允许所有来源
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态文件目录（前端页面）
_static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(_static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=_static_dir), name="static")


# ---------------------------------------------------------------------------
# REST API 端点
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index():
    """返回前端首页"""
    index_path = os.path.join(_static_dir, "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """
    同步对话接口。
    接收用户消息，调用引擎处理，返回结果。
    使用 run_in_executor 包装同步的 engine.run() 调用。
    """
    loop = asyncio.get_event_loop()
    answer = await loop.run_in_executor(None, engine.run, req.message)

    # 获取路由信息
    route = engine.get_last_route()
    mode = "react" if route and route.mode == ExecutionMode.REACT else "plan_execute"
    confidence = route.confidence if route else 0.0

    return {
        "answer": answer,
        "mode": mode,
        "confidence": round(confidence, 4),
    }


@app.get("/api/skills")
async def list_skills():
    """获取所有可用技能列表，包含当前激活的技能标记"""
    skills = engine.list_skills()
    current = engine.get_current_skill()
    current_name = current["name"] if current else ""
    return {
        "skills": skills,
        "current": current_name,
    }


@app.post("/api/skills/switch")
async def switch_skill(req: SkillSwitchRequest):
    """
    切换到指定技能。
    返回切换是否成功以及当前技能信息。
    """
    success = engine.switch_skill(req.name)
    current = engine.get_current_skill()
    return {
        "success": success,
        "current": current,
    }


@app.get("/api/memory")
async def get_memory():
    """获取记忆系统状态摘要"""
    summary = engine.get_memory_summary()
    return {"summary": summary}


@app.get("/api/tools")
async def get_tools():
    """
    获取所有已注册工具列表。
    包含内置工具和 MCP 外部工具。
    """
    registry = get_tool_registry()
    tool_names = registry.list_tools()
    tools = []
    for name in tool_names:
        tool = registry.get(name)
        tools.append({
            "name": name,
            "description": tool.description,
        })

    # MCP 外部工具
    mcp_tools = engine.get_mcp_tools()
    return {
        "builtin_tools": tools,
        "mcp_tools": mcp_tools,
    }


@app.post("/api/report")
async def generate_report(req: ReportRequest):
    """
    生成 HTML 报告。
    返回生成的报告文件路径和 HTML 内容。
    """
    current_skill = engine.get_current_skill()
    skill_name = current_skill["name"] if current_skill else ""

    loop = asyncio.get_event_loop()
    filepath = await loop.run_in_executor(
        None,
        lambda: engine.generate_report(
            title=req.title,
            content=req.content,
            skill_used=skill_name,
        ),
    )

    # 读取生成的 HTML 内容
    html_content = ""
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            html_content = f.read()

    return {
        "filepath": filepath,
        "html": html_content,
    }


@app.get("/api/mcp")
async def get_mcp_status():
    """获取 MCP Server 连接状态"""
    servers = engine.get_mcp_servers()
    tools = engine.get_mcp_tools()
    return {
        "servers": servers,
        "tools": tools,
        "enabled": len(servers) > 0,
    }


@app.get("/api/evolve")
async def get_evolve_report():
    """获取技能进化报告"""
    report = engine.get_skill_evolve_report()
    return {"report": report}


@app.get("/api/approval/stats")
async def get_approval_stats():
    """获取审批统计数据"""
    stats = engine.get_approval_stats()
    pending = engine.get_pending_approval()
    return {
        "stats": stats,
        "pending": pending,
    }


# ---------------------------------------------------------------------------
# WebSocket 实时对话
# ---------------------------------------------------------------------------

@app.websocket("/ws/chat")
async def websocket_chat(ws: WebSocket):
    """
    WebSocket 实时流式对话端点。
    客户端发送 JSON: {"message": "...", "type": "chat"}
    服务端返回 JSON: {"type": "answer|thinking|approval|error", ...}
    """
    await ws.accept()
    _active_ws_connections.append(ws)
    logger.info("WebSocket 客户端已连接")

    try:
        while True:
            # 接收客户端消息
            data = await ws.receive_text()
            try:
                payload = json.loads(data)
            except json.JSONDecodeError:
                await ws.send_json({"type": "error", "message": "无效的 JSON 格式"})
                continue

            msg_type = payload.get("type", "chat")
            message = payload.get("message", "").strip()

            if not message:
                await ws.send_json({"type": "error", "message": "消息不能为空"})
                continue

            if msg_type == "chat":
                # 发送思考中状态
                await ws.send_json({"type": "thinking", "message": "NexusAgent 思考中..."})

                # 后台非阻塞调用
                async def _process_and_respond(user_msg: str, websocket: WebSocket):
                    """在后台执行引擎调用并通过 WebSocket 返回结果"""
                    try:
                        loop = asyncio.get_event_loop()
                        answer = await loop.run_in_executor(None, engine.run, user_msg)

                        route = engine.get_last_route()
                        mode = "react" if route and route.mode == ExecutionMode.REACT else "plan_execute"
                        confidence = route.confidence if route else 0.0

                        await websocket.send_json({
                            "type": "answer",
                            "answer": answer,
                            "mode": mode,
                            "confidence": round(confidence, 4),
                        })
                    except Exception as e:
                        logger.exception("WebSocket 处理消息异常")
                        await websocket.send_json({
                            "type": "error",
                            "message": f"处理出错: {type(e).__name__}: {e}",
                        })

                asyncio.create_task(_process_and_respond(message, ws))

    except WebSocketDisconnect:
        logger.info("WebSocket 客户端已断开")
    except Exception as e:
        logger.exception("WebSocket 连接异常: %s", e)
    finally:
        if ws in _active_ws_connections:
            _active_ws_connections.remove(ws)