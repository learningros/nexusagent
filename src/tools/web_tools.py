"""
Web 工具：网络搜索和网页内容抓取。

web_search: 通过 SerpAPI / Tavily 搜索网络信息（需配置 API Key）
web_fetch: 抓取网页内容并转换为 Markdown 文本
"""

from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from markdownify import markdownify as md

from .base import BaseTool

logger = logging.getLogger(__name__)

# 简易文本提取：去除 HTML 标签和多余空白
_CLEAN_RE = re.compile(r"\s+")


class WebSearchTool(BaseTool):
    """
    网络搜索工具。

    使用 DuckDuckGo Lite（无需 API Key）作为默认搜索引擎。
    后续可替换为 Tavily / SerpAPI。
    """

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return "搜索互联网获取最新信息。输入搜索关键词，返回相关结果列表。"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "搜索关键词",
                },
                "max_results": {
                    "type": "integer",
                    "description": "返回结果数量，默认 5",
                    "default": 5,
                },
            },
            "required": ["query"],
        }

    def execute(self, query: str, max_results: int = 5) -> str:
        """使用 DuckDuckGo Lite 执行搜索"""
        try:
            # 使用 DuckDuckGo Lite HTML 版本（无需 API Key）
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }
            url = f"https://lite.duckduckgo.com/lite/?q={query}"

            with httpx.Client(timeout=15, follow_redirects=True) as client:
                response = client.get(url, headers=headers)
                response.raise_for_status()

            # 解析搜索结果
            soup = BeautifulSoup(response.text, "html.parser")
            results = []

            # DuckDuckGo Lite 的结果在 a 标签中
            for link in soup.find_all("a", class_="result-link")[:max_results]:
                title = link.get_text(strip=True)
                href = link.get("href", "")
                # DuckDuckGo Lite 的链接是重定向 URL，提取实际 URL
                if "uddg=" in href:
                    actual_url = href.split("uddg=")[-1]
                    # URL 解码
                    from urllib.parse import unquote
                    actual_url = unquote(actual_url)
                else:
                    actual_url = href

                if title and actual_url:
                    results.append({"title": title, "url": actual_url})

            if not results:
                # 备选解析方式
                for tr in soup.find_all("tr"):
                    link_tag = tr.find("a")
                    if link_tag and link_tag.get("href"):
                        title = link_tag.get_text(strip=True)
                        href = link_tag["href"]
                        if title and len(title) > 5:
                            results.append({"title": title, "url": href})

            if not results:
                return f"搜索 '{query}' 未找到相关结果。"

            # 格式化输出
            output_lines = [f"搜索 '{query}' 的结果（共 {len(results)} 条）：\n"]
            for i, r in enumerate(results[:max_results], 1):
                output_lines.append(f"{i}. {r['title']}")
                output_lines.append(f"   {r['url']}")

            return "\n".join(output_lines)

        except httpx.TimeoutException:
            return "搜索超时，请稍后重试。"
        except Exception as e:
            return f"搜索失败: {type(e).__name__}: {str(e)}"


class WebFetchTool(BaseTool):
    """
    网页内容抓取工具。

    抓取指定 URL 的网页内容，转换为 Markdown 格式返回。
    """

    @property
    def name(self) -> str:
        return "web_fetch"

    @property
    def description(self) -> str:
        return "抓取网页的全文内容并转换为 Markdown 格式。用于阅读搜索结果中的具体页面。"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "要抓取的网页 URL",
                },
            },
            "required": ["url"],
        }

    def execute(self, url: str) -> str:
        """抓取网页并转换为 Markdown"""
        # URL 基本校验
        parsed = urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            return f"无效的 URL: {url}"

        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }

            with httpx.Client(timeout=20, follow_redirects=True) as client:
                response = client.get(url, headers=headers)
                response.raise_for_status()

            # 解析 HTML
            soup = BeautifulSoup(response.text, "html.parser")

            # 移除不需要的标签
            for tag in soup(["script", "style", "nav", "footer", "header", "aside", "iframe"]):
                tag.decompose()

            # 提取正文
            main_content = soup.find("main") or soup.find("article") or soup.find("body")
            if main_content is None:
                return "无法提取网页正文内容。"

            # 转换为 Markdown
            markdown_text = md(str(main_content), heading_style="ATX")

            # 清理多余空白
            markdown_text = _CLEAN_RE.sub(" ", markdown_text).strip()

            # 截断过长内容
            max_chars = 15000
            if len(markdown_text) > max_chars:
                markdown_text = markdown_text[:max_chars] + f"\n\n... (内容过长，已截断，共 {len(markdown_text)} 字符)"

            return markdown_text

        except httpx.TimeoutException:
            return f"抓取超时: {url}"
        except httpx.HTTPStatusError as e:
            return f"HTTP 错误 {e.response.status_code}: {url}"
        except Exception as e:
            return f"抓取失败: {type(e).__name__}: {str(e)}"