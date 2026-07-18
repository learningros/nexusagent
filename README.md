---
title: NexusAgent
emoji: 🤖
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# NexusAgent - 个人知识工作智能体

基于 LangGraph 的多 Agent 协作平台，支持 ReAct 推理 + Plan-and-Execute 规划、三层记忆、技能切换、质量自检。

## 功能

- **双模式推理**: 简单任务 ReAct 快速响应，复杂任务 Plan-and-Execute 多步规划
- **4 个内置技能**: 专业科研 / 日常使用 / 任务处理 / 汇报制作
- **三层记忆**: 短期对话上下文 + 中期主题持久化 + 长期用户画像
- **Reflection 质量自检**: 自动评估输出质量并迭代改进
- **Docker 安全沙箱**: 隔离执行用户代码
- **Human-in-the-Loop**: 高风险操作暂停等待确认
- **HTML 报告生成**: 支持图表的可视化报告
- **MCP 协议**: 可扩展外部工具生态

## 配置

在 Space 的 **Settings → Variables and secrets** 中添加以下环境变量：

| 变量名 | 说明 | 获取方式 |
|--------|------|----------|
| `DEEPSEEK_API_KEY` | DeepSeek API Key（推荐，Function Calling 最强） | [platform.deepseek.com](https://platform.deepseek.com/) |
| `QWEN_API_KEY` | 通义千问 API Key（永久免费备选） | [dashscope.console.aliyun.com](https://dashscope.console.aliyun.com/) |
| `SILICONFLOW_API_KEY` | 硅基流动 API Key（2000万Token 免费备选） | [cloud.siliconflow.cn](https://cloud.siliconflow.cn/) |

> 至少配置一个 API Key 即可运行。推荐优先配置 DeepSeek。

## 使用

打开 Space 页面即可使用 Web 界面。

- 左侧边栏切换技能、查看系统状态
- 右侧聊天区输入自然语言进行对话
- 支持 `/report` 生成 HTML 报告

## 技术栈

- **推理引擎**: LangGraph + LangChain
- **LLM**: DeepSeek / Qwen（OpenAI 兼容接口）
- **Web 框架**: FastAPI + Uvicorn
- **前端**: 纯原生 HTML/CSS/JS（无框架依赖）