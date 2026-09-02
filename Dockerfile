# 投满分(tmf_v1)在线服务镜像
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_PATH=/app/models/text-clf-model.pkl

# 非 root 运行用户(企业级安全基线)
RUN groupadd -r app && useradd -r -g app app

WORKDIR /app

# 先拷贝依赖清单,充分利用构建缓存
COPY requirements.txt ./
RUN pip install -r requirements.txt \
    && pip install gunicorn

# 仅拷贝在线服务所需代码(离线训练的 src/、data/ 不进入运行时镜像)
COPY wsgi.py ./
COPY app/ ./app/

# 模型目录在运行时以 volume 挂载,此处仅创建空目录占位
RUN mkdir -p /app/models && chown -R app:app /app

USER app

EXPOSE 8000

# 模型加载耗时较长时通过 -t 调大超时;并发/超时按需调整
CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:8000", "-t", "120", \
     "--access-logfile", "-", "--error-logfile", "-", "wsgi:app"]
