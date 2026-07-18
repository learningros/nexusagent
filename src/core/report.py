"""
可视化报告生成模块。

将 Agent 的输出自动转换为结构化的 HTML/Markdown 报告，
支持表格、图表（基于内联 SVG）和多种主题样式。
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import quote

logger = logging.getLogger(__name__)


@dataclass
class ReportSection:
    """报告的独立章节"""
    title: str
    content: str                          # Markdown 文本内容
    section_type: str = "text"            # text / table / chart / code / summary
    data: Any = None                      # 附加数据（表格数据、图表配置等）


@dataclass
class ReportMeta:
    """报告元信息"""
    title: str = "NexusAgent 报告"
    author: str = "NexusAgent"
    generated_at: str = ""
    skill_used: str = ""
    task_description: str = ""

    def __post_init__(self):
        if not self.generated_at:
            self.generated_at = time.strftime("%Y-%m-%d %H:%M:%S")


# 内嵌的 HTML 样式模板
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
<style>
  :root {{
    --primary: #2563eb;
    --primary-light: #dbeafe;
    --text: #1e293b;
    --text-secondary: #64748b;
    --border: #e2e8f0;
    --bg: #ffffff;
    --bg-alt: #f8fafc;
    --success: #16a34a;
    --warning: #d97706;
    --danger: #dc2626;
  }}
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans SC", sans-serif;
    color: var(--text);
    line-height: 1.7;
    background: var(--bg-alt);
    padding: 2rem;
  }}
  .report {{
    max-width: 900px;
    margin: 0 auto;
    background: var(--bg);
    border-radius: 12px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    overflow: hidden;
  }}
  .report-header {{
    background: linear-gradient(135deg, var(--primary), #7c3aed);
    color: white;
    padding: 2.5rem;
  }}
  .report-header h1 {{
    font-size: 1.75rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
  }}
  .report-meta {{
    font-size: 0.875rem;
    opacity: 0.85;
  }}
  .report-body {{ padding: 2rem; }}
  .section {{
    margin-bottom: 2rem;
    padding-bottom: 1.5rem;
    border-bottom: 1px solid var(--border);
  }}
  .section:last-child {{ border-bottom: none; margin-bottom: 0; }}
  .section h2 {{
    font-size: 1.25rem;
    color: var(--primary);
    margin-bottom: 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid var(--primary-light);
  }}
  .section p {{ margin-bottom: 0.75rem; }}
  .section ul, .section ol {{
    padding-left: 1.5rem;
    margin-bottom: 0.75rem;
  }}
  .section li {{ margin-bottom: 0.25rem; }}
  .section strong {{ color: var(--text); }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 1rem 0;
    font-size: 0.9rem;
  }}
  th {{
    background: var(--primary-light);
    color: var(--primary);
    padding: 0.625rem 1rem;
    text-align: left;
    font-weight: 600;
  }}
  td {{
    padding: 0.625rem 1rem;
    border-bottom: 1px solid var(--border);
  }}
  tr:hover td {{ background: var(--bg-alt); }}
  .chart-container {{
    margin: 1rem 0;
    text-align: center;
  }}
  .chart-container svg {{
    max-width: 100%;
    height: auto;
  }}
  pre {{
    background: #1e293b;
    color: #e2e8f0;
    padding: 1.25rem;
    border-radius: 8px;
    overflow-x: auto;
    font-size: 0.85rem;
    line-height: 1.5;
  }}
  code {{
    background: var(--primary-light);
    color: var(--primary);
    padding: 0.125rem 0.375rem;
    border-radius: 4px;
    font-size: 0.85em;
  }}
  pre code {{
    background: none;
    color: inherit;
    padding: 0;
  }}
  .badge {{
    display: inline-block;
    padding: 0.125rem 0.625rem;
    border-radius: 9999px;
    font-size: 0.75rem;
    font-weight: 600;
  }}
  .badge-success {{ background: #dcfce7; color: var(--success); }}
  .badge-warning {{ background: #fef3c7; color: var(--warning); }}
  .badge-danger {{ background: #fee2e2; color: var(--danger); }}
  .summary-box {{
    background: var(--bg-alt);
    border-left: 4px solid var(--primary);
    padding: 1rem 1.25rem;
    border-radius: 0 8px 8px 0;
    margin: 1rem 0;
  }}
  .footer {{
    text-align: center;
    padding: 1.5rem;
    color: var(--text-secondary);
    font-size: 0.8rem;
    border-top: 1px solid var(--border);
  }}
</style>
</head>
<body>
<div class="report">
  <div class="report-header">
    <h1>{title}</h1>
    <div class="report-meta">
      生成者: {author} | 生成时间: {generated_at}
      {skill_line}
    </div>
  </div>
  <div class="report-body">
    {body}
  </div>
  <div class="footer">
    由 NexusAgent v1.0.0 自动生成
  </div>
</div>
</body>
</html>
"""


class MarkdownToHTMLConverter:
    """
    轻量级 Markdown → HTML 转换器。

    支持标题、列表、粗体、斜体、代码块、表格、引用等常见语法。
    不依赖外部库，避免引入 markdown/heavyweight 依赖。
    """

    # 转义 HTML 特殊字符
    @staticmethod
    def _escape(text: str) -> str:
        """转义 HTML 特殊字符"""
        return (
            text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )

    @staticmethod
    def _unescape_code(text: str) -> str:
        """恢复代码块内的 HTML 实体"""
        return text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")

    def convert(self, markdown: str) -> str:
        """
        将 Markdown 文本转换为 HTML。

        Args:
            markdown: Markdown 格式的文本

        Returns:
            HTML 字符串
        """
        lines = markdown.split("\n")
        html_parts: list[str] = []
        in_code_block = False
        in_table = False
        table_rows: list[list[str]] = []
        in_list = False
        list_type = ""  # "ul" or "ol"

        i = 0
        while i < len(lines):
            line = lines[i]

            # 代码块切换
            if line.strip().startswith("```"):
                if in_code_block:
                    html_parts.append("</pre>")
                    in_code_block = False
                else:
                    lang = line.strip()[3:].strip()
                    html_parts.append(f'<pre><code class="language-{lang}">')
                    in_code_block = True
                i += 1
                continue

            # 代码块内原样输出
            if in_code_block:
                html_parts.append(self._unescape_code(self._escape(line)))
                html_parts.append("\n")
                i += 1
                continue

            # 空行：关闭列表
            if not line.strip():
                if in_list:
                    html_parts.append(f"</{list_type}>")
                    in_list = False
                if in_table and table_rows:
                    html_parts.append(self._render_table(table_rows))
                    table_rows = []
                    in_table = False
                i += 1
                continue

            # 标题
            if line.startswith("# "):
                html_parts.append(f"<h1>{self._inline(line[2:])}</h1>")
            elif line.startswith("## "):
                html_parts.append(f"<h2>{self._inline(line[3:])}</h2>")
            elif line.startswith("### "):
                html_parts.append(f"<h3>{self._inline(line[4:])}</h3>")
            # 引用块
            elif line.startswith("> "):
                content = self._inline(line[2:])
                html_parts.append(f'<div class="summary-box">{content}</div>')
            # 无序列表
            elif line.strip().startswith("- ") or line.strip().startswith("* "):
                if not in_list or list_type != "ul":
                    if in_list:
                        html_parts.append(f"</{list_type}>")
                    html_parts.append("<ul>")
                    in_list = True
                    list_type = "ul"
                content = self._inline(line.strip()[2:])
                html_parts.append(f"<li>{content}</li>")
            # 有序列表
            elif len(line.strip()) > 2 and line.strip()[0].isdigit() and ". " in line.strip()[:4]:
                if not in_list or list_type != "ol":
                    if in_list:
                        html_parts.append(f"</{list_type}>")
                    html_parts.append("<ol>")
                    in_list = True
                    list_type = "ol"
                content = self._inline(line.strip().split(". ", 1)[1])
                html_parts.append(f"<li>{content}</li>")
            # 表格行
            elif "|" in line and line.strip().startswith("|"):
                in_table = True
                # 跳过分隔行（|---|---|）
                if set(line.replace("|", "").replace("-", "").replace(":", "").strip()) == {""}:
                    i += 1
                    continue
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                table_rows.append(cells)
            # 普通段落
            else:
                html_parts.append(f"<p>{self._inline(line)}</p>")

            i += 1

        # 收尾：关闭未关闭的标签
        if in_list:
            html_parts.append(f"</{list_type}>")
        if in_table and table_rows:
            html_parts.append(self._render_table(table_rows))

        return "\n".join(html_parts)

    def _inline(self, text: str) -> str:
        """处理行内格式：粗体、斜体、行内代码"""
        # 行内代码（先处理，避免内部被转义）
        parts = text.split("`")
        if len(parts) >= 3:
            result = self._escape(parts[0])
            for j in range(1, len(parts) - 1, 2):
                result += f"<code>{self._unescape_code(parts[j])}</code>"
                result += self._escape(parts[j + 1])
            text = result
        else:
            text = self._escape(text)

        # 粗体
        text = text.replace("**", "<strong>", 1).replace("**", "</strong>", 1)
        # 斜体
        text = text.replace("*", "<em>", 1).replace("*", "</em>", 1)
        return text

    def _render_table(self, rows: list[list[str]]) -> str:
        """将解析出的表格行渲染为 HTML 表格"""
        if not rows:
            return ""
        html = ["<table>"]
        # 第一行作为表头
        header = rows[0]
        html.append("<thead><tr>")
        for cell in header:
            html.append(f"<th>{self._inline(cell)}</th>")
        html.append("</tr></thead>")
        # 其余行为表体
        if len(rows) > 1:
            html.append("<tbody>")
            for row in rows[1:]:
                html.append("<tr>")
                for cell in row:
                    html.append(f"<td>{self._inline(cell)}</td>")
                html.append("</tr>")
            html.append("</tbody>")
        html.append("</table>")
        return "\n".join(html)


class ChartRenderer:
    """
    简易图表渲染器。

    生成内联 SVG 图表（柱状图、饼图），无需外部 JS 库。
    """

    @staticmethod
    def bar_chart(
        title: str,
        data: dict[str, float],
        width: int = 600,
        height: int = 300,
        color: str = "#2563eb",
    ) -> str:
        """
        生成 SVG 柱状图。

        Args:
            title: 图表标题
            data: 标签 → 数值 的映射
            width: SVG 宽度
            height: SVG 高度
            color: 柱体颜色

        Returns:
            SVG HTML 字符串
        """
        if not data:
            return f'<p>无数据</p>'

        labels = list(data.keys())
        values = list(data.values())
        max_val = max(values) if values else 1
        if max_val == 0:
            max_val = 1

        # 布局参数
        margin_left = 60
        margin_bottom = 80
        margin_top = 30
        chart_w = width - margin_left - 20
        chart_h = height - margin_bottom - margin_top
        bar_width = max(10, chart_w // len(labels) - 10)

        svg_parts = [
            f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">',
            f'  <text x="{width // 2}" y="20" text-anchor="middle" font-size="14" font-weight="bold" fill="#1e293b">{ChartRenderer._escape_svg(title)}</text>',
            # Y 轴
            f'  <line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + chart_h}" stroke="#cbd5e1" stroke-width="1"/>',
            # X 轴
            f'  <line x1="{margin_left}" y1="{margin_top + chart_h}" x2="{margin_left + chart_w}" y2="{margin_top + chart_h}" stroke="#cbd5e1" stroke-width="1"/>',
        ]

        # 绘制柱体
        for idx, (label, value) in enumerate(zip(labels, values)):
            bar_h = (value / max_val) * chart_h
            x = margin_left + idx * (bar_width + 10) + 10
            y = margin_top + chart_h - bar_h

            svg_parts.append(
                f'  <rect x="{x}" y="{y}" width="{bar_width}" height="{bar_h}" '
                f'fill="{color}" rx="4" opacity="0.85"/>'
            )
            svg_parts.append(
                f'  <text x="{x + bar_width // 2}" y="{y - 5}" text-anchor="middle" '
                f'font-size="11" fill="#64748b">{value}</text>'
            )
            # X 轴标签
            svg_parts.append(
                f'  <text x="{x + bar_width // 2}" y="{margin_top + chart_h + 20}" '
                f'text-anchor="middle" font-size="11" fill="#64748b" '
                f'transform="rotate(-30, {x + bar_width // 2}, {margin_top + chart_h + 20})">'
                f'{ChartRenderer._escape_svg(label[:10])}</text>'
            )

        svg_parts.append("</svg>")
        return f'<div class="chart-container">{"".join(svg_parts)}</div>'

    @staticmethod
    def pie_chart(
        title: str,
        data: dict[str, float],
        width: int = 400,
        height: int = 300,
    ) -> str:
        """
        生成 SVG 饼图。

        Args:
            title: 图表标题
            data: 标签 → 数值 的映射
            width: SVG 宽度
            height: SVG 高度

        Returns:
            SVG HTML 字符串
        """
        if not data:
            return "<p>无数据</p>"

        colors = ["#2563eb", "#7c3aed", "#16a34a", "#d97706", "#dc2626", "#0891b2", "#c026d3"]
        total = sum(data.values())
        if total == 0:
            return "<p>数据总和为 0</p>"

        cx, cy = width // 2, height // 2
        radius = min(width, height) // 2 - 40

        svg_parts = [
            f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">',
            f'  <text x="{width // 2}" y="20" text-anchor="middle" font-size="14" font-weight="bold" fill="#1e293b">{ChartRenderer._escape_svg(title)}</text>',
        ]

        start_angle = 0
        for idx, (label, value) in enumerate(data.items()):
            fraction = value / total
            end_angle = start_angle + fraction * 360
            color = colors[idx % len(colors)]

            # 计算 SVG arc 路径
            large_arc = 1 if fraction > 0.5 else 0
            start_rad = (start_angle - 90) * 3.14159 / 180
            end_rad = (end_angle - 90) * 3.14159 / 180

            x1 = cx + radius * __import__("math").cos(start_rad)
            y1 = cy + radius * __import__("math").sin(start_rad)
            x2 = cx + radius * __import__("math").cos(end_rad)
            y2 = cy + radius * __import__("math").sin(end_rad)

            if fraction >= 1.0:
                path = f"M {cx} {cy} L {x1} {y1} A {radius} {radius} 0 1 1 {cx - radius} {cy} Z"
            else:
                path = f"M {cx} {cy} L {x1} {y1} A {radius} {radius} 0 {large_arc} 1 {x2} {y2} Z"

            svg_parts.append(f'  <path d="{path}" fill="{color}" opacity="0.85"/>')

            # 标签
            mid_angle = (start_angle + end_angle) / 2
            mid_rad = (mid_angle - 90) * 3.14159 / 180
            label_x = cx + (radius * 0.65) * __import__("math").cos(mid_rad)
            label_y = cy + (radius * 0.65) * __import__("math").sin(mid_rad)
            pct = fraction * 100

            svg_parts.append(
                f'  <text x="{label_x}" y="{label_y}" text-anchor="middle" '
                f'font-size="11" fill="white" font-weight="bold">{pct:.0f}%</text>'
            )

            start_angle = end_angle

        svg_parts.append("</svg>")

        # 图例
        legend_parts = ['<div style="display:flex;flex-wrap:wrap;gap:0.75rem;margin-top:0.5rem;justify-content:center">']
        for idx, (label, _) in enumerate(data.items()):
            c = colors[idx % len(colors)]
            legend_parts.append(
                f'<span style="display:inline-flex;align-items:center;gap:4px;font-size:0.8rem">'
                f'<span style="width:10px;height:10px;border-radius:2px;background:{c}"></span>'
                f'{ChartRenderer._escape_svg(label)}</span>'
            )
        legend_parts.append("</div>")

        return f'<div class="chart-container">{"".join(svg_parts)}{"".join(legend_parts)}</div>'

    @staticmethod
    def _escape_svg(text: str) -> str:
        """转义 SVG 特殊字符"""
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


class ReportGenerator:
    """
    报告生成器。

    将 Agent 的输出内容组装为结构化的 HTML 报告。
    """

    def __init__(self, output_dir: str = "output"):
        self._output_dir = output_dir
        self._md_converter = MarkdownToHTMLConverter()
        self._chart_renderer = ChartRenderer()
        logger.info("ReportGenerator 初始化: output_dir=%s", output_dir)

    def generate(
        self,
        sections: list[ReportSection],
        meta: Optional[ReportMeta] = None,
        output_filename: str = "",
    ) -> str:
        """
        生成完整的 HTML 报告。

        Args:
            sections: 报告章节列表
            meta: 报告元信息
            output_filename: 输出文件名（不含路径）。为空则自动生成。

        Returns:
            生成的 HTML 文件路径
        """
        meta = meta or ReportMeta()

        # 渲染各章节
        body_parts = []
        for section in sections:
            body_parts.append(self._render_section(section))

        body = "\n".join(body_parts)

        # 技能信息行
        skill_line = ""
        if meta.skill_used:
            skill_line = f" | 使用技能: {meta.skill_used}"

        # 填充模板
        html = HTML_TEMPLATE.format(
            title=meta.title,
            author=meta.author,
            generated_at=meta.generated_at,
            skill_line=skill_line,
            body=body,
        )

        # 确定输出路径
        if not output_filename:
            safe_title = "".join(
                c for c in meta.title if c.isalnum() or c in (" ", "_", "-")
            ).strip()[:30]
            output_filename = f"{safe_title or 'report'}.html"

        os.makedirs(self._output_dir, exist_ok=True)
        filepath = os.path.join(self._output_dir, output_filename)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(html)

        logger.info("报告已生成: %s", filepath)
        return filepath

    def _render_section(self, section: ReportSection) -> str:
        """
        渲染单个章节为 HTML。

        根据章节类型选择不同的渲染方式。
        """
        html_parts = [f'<div class="section">']
        html_parts.append(f"<h2>{self._md_converter._escape(section.title)}</h2>")

        if section.section_type == "chart" and section.data:
            # 图表章节
            chart_type = section.data.get("type", "bar")
            chart_title = section.data.get("title", section.title)
            chart_data = section.data.get("data", {})

            if chart_type == "pie":
                chart_html = self._chart_renderer.pie_chart(chart_title, chart_data)
            else:
                chart_html = self._chart_renderer.bar_chart(chart_title, chart_data)
            html_parts.append(chart_html)

            if section.content:
                html_parts.append(self._md_converter.convert(section.content))

        elif section.section_type == "table" and section.data:
            # 表格章节
            html_parts.append(self._render_data_table(section.data))
            if section.content:
                html_parts.append(self._md_converter.convert(section.content))

        elif section.section_type == "code":
            # 代码章节
            lang = section.data.get("language", "") if isinstance(section.data, dict) else ""
            html_parts.append(f'<pre><code class="language-{lang}">{self._md_converter._unescape_code(self._md_converter._escape(section.content))}</code></pre>')

        elif section.section_type == "summary":
            # 摘要框
            html_parts.append(f'<div class="summary-box">{self._md_converter.convert(section.content)}</div>')

        else:
            # 默认：Markdown 文本
            html_parts.append(self._md_converter.convert(section.content))

        html_parts.append("</div>")
        return "\n".join(html_parts)

    def _render_data_table(self, data: dict[str, Any]) -> str:
        """
        将字典数据渲染为 HTML 表格。

        支持两种格式：
        1. {"headers": [...], "rows": [[...], ...]}
        2. {"key1": "val1", "key2": "val2", ...}  (自动转键值表)
        """
        if "headers" in data and "rows" in data:
            headers = data["headers"]
            rows = data["rows"]
        else:
            headers = ["项目", "内容"]
            rows = [[k, str(v)] for k, v in data.items()]

        html = ["<table><thead><tr>"]
        for h in headers:
            html.append(f"<th>{self._md_converter._escape(h)}</th>")
        html.append("</tr></thead><tbody>")
        for row in rows:
            html.append("<tr>")
            for cell in row:
                html.append(f"<td>{self._md_converter._escape(str(cell))}</td>")
            html.append("</tr>")
        html.append("</tbody></table>")
        return "\n".join(html)

    def quick_report(
        self,
        title: str,
        content: str,
        output_filename: str = "",
        skill_used: str = "",
    ) -> str:
        """
        快速生成单章节报告。

        适用于简单的输出转报告场景。

        Args:
            title: 报告标题
            content: Markdown 内容
            output_filename: 输出文件名
            skill_used: 使用的技能名称

        Returns:
            生成的 HTML 文件路径
        """
        section = ReportSection(
            title="内容",
            content=content,
            section_type="text",
        )
        meta = ReportMeta(
            title=title,
            skill_used=skill_used,
        )
        return self.generate([section], meta, output_filename)