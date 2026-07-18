"""
NexusAgent Web 启动入口。
Zeabur / 云平台部署时使用此文件作为启动点。
"""

import logging
import os
import sys

# 确保项目根目录在 Python 路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import uvicorn

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

if __name__ == "__main__":
    # Zeabur 会注入 PORT 和 HOST 环境变量
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run(
        "src.web.server:app",
        host=host,
        port=port,
        workers=1,
        log_level="info",
    )