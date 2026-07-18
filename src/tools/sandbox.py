"""
Docker 安全沙箱：在隔离容器中执行代码和文件操作。

提供资源限制（CPU / 内存 / 执行时间）和安全隔离。
使用 subprocess 调用 Docker CLI（避免 docker-py 依赖）。
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import time
from typing import Optional

from .base import BaseTool

logger = logging.getLogger(__name__)


class DockerSandbox:
    """
    Docker 安全沙箱管理器。

    在隔离的 Docker 容器中执行代码，限制资源和网络访问。
    """

    def __init__(
        self,
        image: str = "python:3.11-slim",
        cpu_limit: float = 1.0,
        memory_limit: str = "512m",
        timeout: int = 30,
    ):
        self._image = image
        self._cpu_limit = cpu_limit
        self._memory_limit = memory_limit
        self._timeout = timeout

    def _docker_available(self) -> bool:
        """检查 Docker 是否可用"""
        try:
            result = subprocess.run(
                ["docker", "--version"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False

    def execute_code(self, code: str, language: str = "python") -> str:
        """
        在沙箱中执行代码。

        Args:
            code: 要执行的代码
            language: 编程语言（目前仅支持 python）

        Returns:
            执行结果（stdout + stderr）
        """
        if not self._docker_available():
            return "错误：Docker 不可用。请安装 Docker 并确保服务正在运行。"

        if language != "python":
            return f"错误：目前仅支持 Python，不支持 {language}"

        # 创建临时文件存放代码
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as f:
            f.write(code)
            temp_file = f.name

        try:
            # 构建 docker run 命令
            cmd = [
                "docker", "run",
                "--rm",  # 运行后自动删除容器
                "--network", "none",  # 禁用网络
                "--cpus", str(self._cpu_limit),
                "--memory", self._memory_limit,
                "--read-only",  # 只读根文件系统
                "-v", f"{temp_file}:/tmp/script.py:ro",  # 挂载代码文件
                self._image,
                "python", "-u", "/tmp/script.py",  # -u 禁用输出缓冲
            ]

            logger.info("Docker 执行: timeout=%ds, cpus=%s, memory=%s",
                        self._timeout, self._cpu_limit, self._memory_limit)

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self._timeout,
            )

            output = result.stdout
            if result.stderr:
                output += f"\n[STDERR]\n{result.stderr}"

            if result.returncode != 0:
                return f"执行失败 (exit code {result.returncode}):\n{output}"

            return output

        except subprocess.TimeoutExpired:
            return f"执行超时 (超过 {self._timeout} 秒)"
        except Exception as e:
            return f"沙箱执行错误: {type(e).__name__}: {e}"
        finally:
            # 清理临时文件
            try:
                os.unlink(temp_file)
            except OSError:
                pass

    def execute_command(self, command: list[str]) -> str:
        """
        在沙箱中执行命令。

        Args:
            command: 命令参数列表

        Returns:
            执行结果
        """
        if not self._docker_available():
            return "错误：Docker 不可用。"

        cmd = [
            "docker", "run",
            "--rm",
            "--network", "none",
            "--cpus", str(self._cpu_limit),
            "--memory", self._memory_limit,
            self._image,
        ] + command

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self._timeout,
            )
            output = result.stdout
            if result.stderr:
                output += f"\n[STDERR]\n{result.stderr}"
            return output
        except subprocess.TimeoutExpired:
            return f"执行超时 (超过 {self._timeout} 秒)"
        except Exception as e:
            return f"命令执行错误: {type(e).__name__}: {e}"


class PythonSandboxTool(BaseTool):
    """
    Python 代码执行工具（沙箱版）。

    在 Docker 容器中安全执行 Python 代码。
    """

    def __init__(self, sandbox: Optional[DockerSandbox] = None):
        self._sandbox = sandbox or DockerSandbox()

    @property
    def name(self) -> str:
        return "python_sandbox"

    @property
    def description(self) -> str:
        return (
            "在安全的 Docker 沙箱中执行 Python 代码。"
            "支持数据分析、计算、字符串处理等。"
            "代码在隔离环境中运行，无法访问宿主机。"
        )

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "要执行的 Python 代码",
                },
            },
            "required": ["code"],
        }

    def execute(self, code: str) -> str:
        """在沙箱中执行 Python 代码"""
        return self._sandbox.execute_code(code, language="python")


class TerminalSandboxTool(BaseTool):
    """
    终端命令执行工具（沙箱版）。

    在 Docker 容器中安全执行 shell 命令。
    """

    def __init__(self, sandbox: Optional[DockerSandbox] = None):
        self._sandbox = sandbox or DockerSandbox()

    @property
    def name(self) -> str:
        return "terminal_sandbox"

    @property
    def description(self) -> str:
        return (
            "在安全的 Docker 沙箱中执行终端命令。"
            "支持文件查看、目录列表等只读操作。"
            "网络已禁用，无法访问外部。"
        )

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "要执行的命令（如 'ls', 'cat file.txt'）",
                },
            },
            "required": ["command"],
        }

    def execute(self, command: str) -> str:
        """在沙箱中执行命令"""
        parts = command.split()
        return self._sandbox.execute_command(parts)