# Sophon LLMOps 文本分类在线服务镜像
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_PATH=/app/models/text-clf-model.pkl

# 非 root 运行用户(企业级安全基线)
RUN groupadd -r app && useradd -r -g app app

WORKDIR /app

# 先拷贝依赖清单,充分利用构建缓存
# BERT(v3)为可选项:默认不装 torch/transformers,镜像轻、构建快,容器内提供 v1/v2;
# 需要 v3 时加 --build-arg INSTALL_BERT=1
COPY requirements.txt requirements-bert.txt ./
# pip 走国内源(默认腾讯云;清华曾 403、阿里云 torch wheel 曾 hash 不符。
# 境外构建可 --build-arg PIP_INDEX= 覆盖为官方源)
ARG PIP_INDEX='-i https://mirrors.cloud.tencent.com/pypi/simple/'
ARG INSTALL_BERT=0
RUN pip install $PIP_INDEX -r requirements.txt \
    && if [ "$INSTALL_BERT" = "1" ]; then pip install $PIP_INDEX -r requirements-bert.txt; fi \
    && pip install $PIP_INDEX gunicorn

# 仅拷贝在线服务所需代码与轻量运行资产
# (在线推理会用到 src.utils.preprocess_text 与 data 下类别清单/停用词,
#  故 src/ 及两个小数据文件需进镜像;离线训练语料等大文件不进入镜像)
COPY wsgi.py ./
COPY app/ ./app/
COPY src/ ./src/
COPY deploy/ ./deploy/
COPY data/tmf_class.txt ./data/tmf_class.txt
COPY data/stopwords.txt ./data/stopwords.txt

# 模型目录在运行时以 volume 挂载,此处仅创建空目录占位
RUN mkdir -p /app/models && chown -R app:app /app

USER app

EXPOSE 8000

# worker 数与超时在 deploy/gunicorn.conf.py，可用 GUNICORN_WORKERS 覆盖
CMD ["gunicorn", "--config", "/app/deploy/gunicorn.conf.py", "wsgi:app"]
