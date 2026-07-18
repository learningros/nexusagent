"""
NexusAgent CLI 入口。

提供命令行交互界面，支持自然语言对话和命令操作。
v1.0.0: 完整功能 — 记忆、技能、Reflection、沙箱、
Human-in-the-Loop、报告生成、MCP、技能进化。
"""

from __future__ import annotations

import logging
import sys

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from src.core.config import get_config, AgentConfig
from src.core.engine import NexusEngine
from src.core.human_loop import RiskLevel
from src.core.report import ReportSection, ReportMeta
from src.core.router import ExecutionMode
from src.tools.base import ToolRegistry, get_tool_registry
from src.tools.file_tools import FileReadTool, FileWriteTool
from src.tools.web_tools import WebSearchTool, WebFetchTool
from src.tools.sandbox import PythonSandboxTool, TerminalSandboxTool


def setup_logging(config: AgentConfig) -> None:
    """配置日志"""
    logging.basicConfig(
        level=getattr(logging, config.log_level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def register_default_tools(registry: ToolRegistry) -> None:
    """注册所有内置工具"""
    registry.register(FileReadTool())
    registry.register(FileWriteTool())
    registry.register(WebSearchTool())
    registry.register(WebFetchTool())
    registry.register(PythonSandboxTool())
    registry.register(TerminalSandboxTool())


def print_banner(console: Console) -> None:
    """打印启动横幅"""
    banner = """
[bold cyan]NexusAgent v1.0.0[/bold cyan]
[dim]个人知识工作智能体 · 全功能版[/dim]

[bold]执行模式:[/bold]
  简单任务 → [cyan]ReAct[/cyan]（快速响应）
  复杂任务 → [cyan]Plan-and-Execute[/cyan]（自动规划 + 多步执行）

[bold]核心能力:[/bold]
  [green]三[/green]层记忆  [green]4[/green]个内置技能  Reflection 自检  Docker 沙箱
  Human-in-the-Loop  HTML 报告  MCP 协议  技能进化

[bold]可用命令:[/bold]
  [cyan]/skills[/cyan]        - 查看可用技能列表
  [cyan]/skill <name>[/cyan]  - 切换到指定技能
  [cyan]/memory[/cyan]        - 查看记忆系统状态
  [cyan]/tools[/cyan]         - 查看可用工具列表
  [cyan]/mode[/cyan]          - 查看当前路由模式
  [cyan]/report[/cyan]        - 将上次回复生成 HTML 报告
  [cyan]/evolve[/cyan]        - 查看技能进化报告
  [cyan]/mcp[/cyan]           - 查看 MCP Server 状态
  [cyan]/approval[/cyan]      - 查看审批统计
  [cyan]/clear[/cyan]         - 清除对话历史
  [cyan]/quit[/cyan]          - 退出

[bold]内置技能:[/bold] research, daily, task, report
"""
    console.print(Panel(banner, border_style="cyan", padding=(1, 2)))


def run_cli() -> None:
    """运行 CLI 主循环"""
    console = Console()
    config = get_config()
    setup_logging(config)

    # 初始化工具
    registry = get_tool_registry()
    register_default_tools(registry)

    # 创建统一引擎
    try:
        engine = NexusEngine(tool_registry=registry)
    except ValueError as e:
        console.print(f"[red]错误: {e}[/red]")
        console.print("[yellow]请复制 .env.example 为 .env 并填入 API Key[/yellow]")
        sys.exit(1)

    print_banner(console)

    # 保存最后一次回复（用于 /report 命令）
    last_answer = ""
    last_task = ""

    # 主循环
    while True:
        try:
            user_input = Prompt.ask("\n[bold green]你[/bold green]")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]再见！[/dim]")
            break

        cmd = user_input.strip().lower()

        # --- 命令处理 ---

        if cmd == "/quit":
            console.print("[dim]再见！[/dim]")
            break

        if cmd == "/tools":
            tools = registry.list_tools()
            console.print(f"\n[bold]已注册工具 ({len(tools)}):[/bold]")
            for name in tools:
                tool = registry.get(name)
                console.print(f"  [cyan]{name}[/cyan] - {tool.description}")
            # MCP 工具
            mcp_tools = engine.get_mcp_tools()
            if mcp_tools:
                console.print(f"\n[bold]MCP 外部工具 ({len(mcp_tools)}):[/bold]")
                for t in mcp_tools:
                    console.print(f"  [magenta]{t['name']}[/magenta] - {t['description']}")
            continue

        if cmd == "/skills":
            skills = engine.list_skills()
            current = engine.get_current_skill()
            console.print(f"\n[bold]可用技能 ({len(skills)}):[/bold]")
            for s in skills:
                marker = " [yellow]*当前*[/yellow]" if current and current["name"] == s["name"] else ""
                console.print(f"  [cyan]{s['name']}[/cyan] - {s['display_name']} ({s['description']}){marker}")
            console.print("\n[dim]使用 /skill <name> 切换技能[/dim]")
            continue

        if cmd.startswith("/skill "):
            skill_name = user_input.strip().split(" ", 1)[1]
            success = engine.switch_skill(skill_name)
            if success:
                skill = engine.get_current_skill()
                console.print(f"[green]已切换到技能: {skill['display_name']}[/green]")
            else:
                available = ", ".join(s["name"] for s in engine.list_skills())
                console.print(f"[red]技能 '{skill_name}' 不存在。可用: {available}[/red]")
            continue

        if cmd == "/memory":
            summary = engine.get_memory_summary()
            console.print(f"\n{summary}")
            continue

        if cmd == "/mode":
            route = engine.get_last_route()
            if route:
                mode_label = "ReAct" if route.mode == ExecutionMode.REACT else "Plan-and-Execute"
                console.print(f"\n最近路由: [cyan]{mode_label}[/cyan] (置信度: {route.confidence:.0%})")
                console.print(f"理由: {route.reason}")
            else:
                console.print("[dim]尚无路由记录[/dim]")
            continue

        if cmd == "/report":
            if not last_answer:
                console.print("[yellow]暂无回复内容可生成报告[/yellow]")
                continue
            console.print("[bold cyan]正在生成 HTML 报告...[/bold cyan]")
            with console.status("生成中...", spinner="dots"):
                filepath = engine.generate_report(
                    title=last_task[:50] or "NexusAgent 报告",
                    content=last_answer,
                    skill_used=(engine.get_current_skill() or {}).get("name", ""),
                )
            console.print(f"[green]报告已生成: {filepath}[/green]")
            continue

        if cmd == "/evolve":
            console.print("[bold cyan]技能进化分析...[/bold cyan]")
            report = engine.get_skill_evolve_report()
            console.print(report)
            continue

        if cmd == "/mcp":
            servers = engine.get_mcp_servers()
            if not servers:
                console.print("[dim]MCP 未启用或无已连接的 Server[/dim]")
                console.print("[dim]设置 MCP_ENABLED=true 并配置 mcp_servers.json[/dim]")
            else:
                table = Table(title="MCP Server 状态")
                table.add_column("名称", style="cyan")
                table.add_column("状态")
                table.add_column("工具数")
                for s in servers:
                    status = "[green]已连接[/green]" if s["connected"] else "[red]未连接[/red]"
                    table.add_row(s["name"], status, str(s["tools_count"]))
                console.print(table)
            continue

        if cmd == "/approval":
            stats = engine.get_approval_stats()
            console.print(f"\n[bold]审批统计:[/bold]")
            console.print(f"  总请求: {stats['total_requests']}")
            console.print(f"  自动批准: {stats['auto_approved']}")
            console.print(f"  用户批准: {stats['approved']}")
            console.print(f"  用户拒绝: {stats['rejected']}")
            pending = engine.get_pending_approval()
            if pending:
                console.print(f"\n[yellow]有待处理的审批请求: {pending['request_id']}[/yellow]")
            else:
                console.print("\n[dim]无待处理的审批请求[/dim]")
            continue

        if cmd == "/clear":
            # 重置单例以清除状态
            from src.core.memory import reset_memory_manager
            from src.core.human_loop import reset_human_loop_manager
            from src.core.skills import reset_skill_router
            from src.core.skill_evolver import reset_skill_evolver
            reset_memory_manager()
            reset_human_loop_manager()
            reset_skill_router()
            reset_skill_evolver()
            engine = NexusEngine(tool_registry=registry)
            last_answer = ""
            console.print("[dim]所有状态已清除[/dim]")
            continue

        if not user_input.strip():
            continue

        # --- 调用引擎 ---

        # 检查是否需要审批（高风险命令示例）
        if user_input.strip().startswith("/approve "):
            parts = user_input.strip().split(" ", 2)
            if len(parts) >= 2:
                req_id = parts[1]
                approved = len(parts) < 3 or parts[2].lower() not in ("n", "no", "reject")
                engine.handle_approval(req_id, approved)
                console.print(f"[green]审批已处理: {req_id} ({'批准' if approved else '拒绝'})[/green]")
                continue

        with console.status("[bold cyan]NexusAgent 思考中...[/bold cyan]", spinner="dots"):
            try:
                answer = engine.run(user_input)
            except ValueError as e:
                console.print(f"\n[red]配置错误: {e}[/red]")
                continue
            except Exception as e:
                console.print(f"\n[red]运行时错误: {type(e).__name__}: {e}[/red]")
                continue

        # 保存回复
        last_answer = answer
        last_task = user_input

        # 显示路由信息和结果
        route = engine.get_last_route()
        if route:
            mode_label = "[cyan]ReAct[/cyan]" if route.mode == ExecutionMode.REACT else "[yellow]Plan-and-Execute[/yellow]"
            console.print(f"  [dim]模式: {mode_label} ({route.confidence:.0%})[/dim]")

        console.print(f"\n[bold cyan]NexusAgent[/bold cyan]")
        console.print(answer)


if __name__ == "__main__":
    run_cli()