"""
文件读写工具。

支持读取本地文件内容和写入文件，是 NexusAgent 最基础的工具之一。
"""

from __future__ import annotations

import os
from typing import Any

from .base import BaseTool


class FileReadTool(BaseTool):
    """读取本地文件内容"""

    @property
    def name(self) -> str:
        return "file_read"

    @property
    def description(self) -> str:
        return "读取指定路径的文件内容。支持文本文件（.txt, .md, .py, .json, .csv 等）。"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "要读取的文件绝对路径或相对路径",
                },
                "encoding": {
                    "type": "string",
                    "description": "文件编码，默认 utf-8",
                    "default": "utf-8",
                },
            },
            "required": ["file_path"],
        }

    def execute(self, file_path: str, encoding: str = "utf-8") -> str:
        """读取文件并返回内容"""
        # 安全检查：防止路径遍历（在文件存在性检查之前）
        if ".." in file_path:
            return "错误：文件路径中不允许包含 '..'"

        if not os.path.exists(file_path):
            return f"错误：文件不存在: {file_path}"

        try:
            with open(file_path, "r", encoding=encoding) as f:
                content = f.read()

            # 对过长的内容做截断
            max_chars = 10000
            if len(content) > max_chars:
                content = content[:max_chars] + f"\n\n... (文件过长，已截断，共 {len(content)} 字符)"
                return content

            return content
        except UnicodeDecodeError:
            return f"错误：无法以 {encoding} 编码读取文件，请尝试其他编码（如 gbk）"
        except Exception as e:
            return f"读取文件失败: {type(e).__name__}: {str(e)}"


class FileWriteTool(BaseTool):
    """写入内容到本地文件"""

    @property
    def name(self) -> str:
        return "file_write"

    @property
    def description(self) -> str:
        return "将内容写入指定路径的文件。如果文件已存在则覆盖，如果目录不存在则自动创建。"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "要写入的文件路径",
                },
                "content": {
                    "type": "string",
                    "description": "要写入的文件内容",
                },
                "encoding": {
                    "type": "string",
                    "description": "文件编码，默认 utf-8",
                    "default": "utf-8",
                },
            },
            "required": ["file_path", "content"],
        }

    def execute(self, file_path: str, content: str, encoding: str = "utf-8") -> str:
        """写入文件"""
        # 安全检查
        if ".." in file_path:
            return "错误：文件路径中不允许包含 '..'"

        try:
            # 自动创建目录
            dir_path = os.path.dirname(file_path)
            if dir_path and not os.path.exists(dir_path):
                os.makedirs(dir_path, exist_ok=True)

            with open(file_path, "w", encoding=encoding) as f:
                f.write(content)

            return f"成功写入文件: {file_path}（{len(content)} 字符）"
        except Exception as e:
            return f"写入文件失败: {type(e).__name__}: {str(e)}"