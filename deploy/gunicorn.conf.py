"""Gunicorn 配置。

在线服务以 sync worker 跑 Flask 应用。BERT 权重较大，每个 worker 都会
加载一份，worker 数按机器内存调整。演示环境默认 2 个 worker。

环境变量:
    GUNICORN_WORKERS   worker 数，默认 2
    GUNICORN_TIMEOUT   请求超时秒数，默认 120
"""

import multiprocessing
import os

bind = os.getenv("GUNICORN_BIND", "0.0.0.0:8000")
workers = int(os.getenv("GUNICORN_WORKERS", "2"))
worker_class = "sync"
threads = int(os.getenv("GUNICORN_THREADS", "1"))

timeout = int(os.getenv("GUNICORN_TIMEOUT", "120"))
graceful_timeout = 30
keepalive = 5
max_requests = 2000
max_requests_jitter = 200

accesslog = "-"
errorlog = "-"
loglevel = os.getenv("GUNICORN_LOGLEVEL", "info")

# 模型在应用启动时懒加载，preload 只省下导入开销，不省模型内存
preload_app = False

_cpu = multiprocessing.cpu_count()
workers = max(1, min(workers, _cpu))
