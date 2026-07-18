# NexusAgent 部署 Dockerfile
# 适用于 Zeabur / Docker 云平台

FROM python:3.11-slim

# 设置时区和环境变量
ENV TZ=Asia/Shanghai
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PORT=8080
ENV HOST=0.0.0.0

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    tzdata \
    && ln -snf /usr/share/zoneinfo/$TZ /etc/localtime \
    && echo $TZ > /etc/timezone \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# 设置工作目录
WORKDIR /app

# 先复制依赖文件，利用 Docker 缓存层
COPY pyproject.toml ./

# 安装 Python 依赖
RUN pip install --no-cache-dir -e .

# 复制项目源码
COPY src/ ./src/
COPY app.py ./

# 创建数据目录（记忆系统持久化）
RUN mkdir -p /app/data /app/output /app/skills

# 暴露端口（Zeabur 使用 PORT 环境变量动态绑定）
EXPOSE 8080

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/api/skills')" || exit 1

# 启动
CMD ["python", "app.py"]