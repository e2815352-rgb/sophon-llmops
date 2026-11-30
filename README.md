# Sophon LLMOps · 二手奢品品类分类服务复刻版

> **个人演示版声明**：本项目是本人根据此前在公司参与的项目，用公开技术栈独立复刻的个人版本，用于技术展示与学习交流。代码与文档均为个人实现，数据集为公开语料，不含任何公司内部代码、业务数据与机密信息，也不涉及公司名称。

面向二手奢侈品交易场景的商品短文本分类与多版本推理服务：把平台上的商品标题自动归到包袋、腕表、珠宝等品类，为搜索召回、频道分发与鉴定派单提供模型支撑。

![奢品品类分类台界面](docs/sophon-ui.png)

---

## 一、项目背景

二手奢侈品平台上的每件商品从收货到上架都要归到十个品类里，类目决定三件事：商品挂在哪个频道，用户搜索时能不能被召回，收货后派给哪一类鉴定师。这个行业的商品信息是短文本，标题只有几十个字，还夹着品牌缩写、成色和型号俗称，品类边界又天然模糊，例如卡地亚既做珠宝也做腕表。因此平台需要内嵌一个子任务：**把商品短文本自动多分类，落到对应品类与鉴定线**。本项目正是这一功能的服务化实现，完整覆盖数据清洗、模型训练、离线评估与在线推理。

## 二、功能概述

本项目采用经典的 **离线训练 + 在线推理** 分离架构：

- **离线侧**：对原始语料做清洗、预处理，训练文本分类模型并导出产物。
- **在线侧**：以 Flask 提供 HTTP 服务，接收短文本，返回其所属商品品类。

| 环节 | 入口 | 说明 |
| --- | --- | --- |
| 离线训练流水线 | `run_pipeline.py` | 编排 数据准备 → 训练导出 → 模型评估 |
| 在线推理服务 | `wsgi.py` | Flask 应用启动入口（应用工厂） |
| 分类接口 | `POST /api/v1/classify`、`POST /api/v2/classify`、`POST /api/v3/classify` | 短文本 → 类别（v1 随机森林 / v2 fastText / v3 BERT） |

## 三、技术栈

- **语言**：Python 3.12
- **离线建模**：jieba（分词）、fastText（词向量 + n-gram + 分类，训练后量化）、scikit-learn（评估报告）、pandas / numpy（数据处理）；
  v3 另用 PyTorch + 🤗 Transformers 在 CUDA 上微调 **bert-base-chinese**（经 hf-mirror 拉取基座，产物自包含导出）
- **在线服务**：Flask + flask-cors（应用工厂模式 + 蓝图 + 版本化路由）
- **数据处理**：tqdm（进度）、jieba 自定义停用词

## 四、数据集

演示数据为公开的今日头条新闻标题短文本语料，位于 `data/raw/` 下，`\t` 分隔，一行一条。这份语料用于验证训练与推理链路的技术效果，业务口径按二手奢侈品商品分类场景组织，前端演示页展示的是商品品类分类台的交互形态，换成同格式的商品标题数据即可直接复用整套流水线。

```
标题文本\t类别编号
```

| 文件 | 行数 | 用途 |
| --- | --- | --- |
| `data/raw/tmf_train.txt` | 180，000 | 训练集 |
| `data/raw/tmf_valid.txt` | 10，000 | 验证集 |
| `data/raw/tmf_test.txt` | 10，000 | 测试集 |

- 类别共 10 个，清单见 `data/tmf_class.txt`（finance / realty / stocks / education / science / society / politics / sports / game / entertainment）。
- 类别编号为整数，与 `data/tmf_class.txt` 中类别顺序对应。
- 停用词表：`data/stopwords.txt`。

## 五、目录结构

```
sophon-llmops/
├── run_pipeline.py        # 离线训练流水线入口（编排 Step1~3）
├── wsgi.py                # Web 服务启动入口（gunicorn 可挂载 wsgi:app）
├── requirements.txt       # Python 依赖(v1、v2 推理所需的最小集)
├── requirements-bert.txt  # 可选:v3(BERT)在线推理所需 torch+transformers
├── src/                   # —— 离线模型侧 ——
│   ├── config.py          # 训练侧配置（路径、超参，dataclass）
│   ├── data_eda.py        # 探索性数据分析（EDA）
│   ├── data_pre.py        # 数据清洗与预处理
│   ├── model_train.py     # 特征工程 + 模型训练与导出
│   ├── model_train_bert.py# (v3)微调 bert-base-chinese → models/bert-v3
│   ├── model_eval_bert.py # (v3)在独立 test 上评估 BERT
│   ├── model_eval.py      # 模型评估
│   └── utils.py           # 通用工具
├── app/                   # —— 在线服务侧（Flask）——
│   ├── __init__.py        # 应用工厂 create_app()：配置加载/蓝图注册/全局钩子
│   ├── config.py          # Web 配置（dev / prod / test 环境映射）
│   ├── prediction.py      # 分类接口蓝图(v1 /api/v1、v2 /api/v2、v3 BERT /api/v3)
│   └── templates/
│       └── ui.html        # 交互演示页(单条+批量，默认走 /api/v2)
├── data/
│   ├── raw/               # 原始语料（训练/验证/测试）
│   ├── pre/               # 预处理后产物
│   ├── stopwords.txt      # 停用词
│   └── tmf_class.txt      # 类别清单
├── models/                # 训练产物（已 gitignore）;v3 为自包含目录 bert-v3/
├── logs/                  # 日志目录
└── tests/                 # 测试目录
```

## 六、安装与运行

```bash
# 1. 准备 Python 3.12 环境
conda create -n tmf_venv python=3.12
conda activate tmf_venv

# 2. 安装依赖
pip install -r requirements.txt
```

## 七、使用说明

### 1. 离线训练流水线

```bash
python run_pipeline.py
```

流水线规划了三个步骤：

1. **数据清洗与准备**（对应 `src/data_eda.py` + `src/data_pre.py`）;
2. **训练并导出分类模型**（对应 `src/model_train.py`：fastText 训练后量化，产物写往 `models/text-clf-model.ftz`）;
3. **模型评估**（对应 `src/model_eval.py`，加载 `.ftz` 在独立 test 上约 90% 准确率）。

### 2. 启动在线服务（开发模式）

```bash
python wsgi.py          # 默认 127.0.0.1:5000
```

内置商品品类分类台，默认走 v2 fastText 模型，支持单条与批量，本地启动服务后即可打开使用，界面效果见文首截图。

分类接口提供三个模型版本（返回结构一致）：v1 随机森林 `POST /api/v1/classify(/batch)`、v2 fastText（推荐，test 约 90%）`POST /api/v2/classify(/batch)`、v3 BERT（bert-base-chinese 微调）`POST /api/v3/classify(/batch)`。下方 curl 以 v2 为例；**v3** 需先 `pip install -r requirements-bert.txt` 并运行 `python -m src.model_train_bert` 产出 `models/bert-v3`（首次运行会自动经 hf-mirror 拉取基座权重）。

```bash
# 1) 单条预测 —— GET（浏览器 / curl 均可，模型懒加载，首次调用略慢）
curl "http://127.0.0.1:5000/api/v2/classify?text=上海新房今日开盘八折"

# 2) 单条预测 —— POST（JSON body）
curl -X POST http://127.0.0.1:5000/api/v2/classify \
     -H "Content-Type: application/json" \
     -d '{"text": "国足今晚客场迎战日本"}'

# 3) 批量预测
curl -X POST http://127.0.0.1:5000/api/v2/classify/batch \
     -H "Content-Type: application/json" \
     -d '{"texts": ["今日沪深两市集体高开", "苹果发布新款折叠屏手机"]}'

# 4) 换用 v3(BERT)单条(需已训练 models/bert-v3,详见上文)
curl -X POST http://127.0.0.1:5000/api/v3/classify \
     -H "Content-Type: application/json" \
     -d '{"text": "国足今晚客场迎战日本"}'
```

响应格式（单条成功）：

```json
{"code": 200, "message": "success",
 "data": {"text": "上海新房今日开盘八折", "label": 1, "category": "realty",
          "confidence": 0.87,
          "top5": [{"label": 1, "category": "realty", "confidence": 0.87}, ...]}}
```

**生产部署参考**（务必置于 Nginx 等反向代理之后）：

```bash
gunicorn -w 4 -b 0.0.0.0:8000 -t 120 wsgi:app
```

> 若模型加载耗时较长，可通过 `-t` 提高 gunicorn 超时，或在应用内做延迟加载。

## 八、开发状态（现状与规划）

离线训练 + 在线推理主链路已完成并可用，`python run_pipeline.py` 一键复现：

| 模块 | 状态 |
| --- | --- |
| 离线流水线 `run_pipeline.py` + `src/*` | ✅ 数据清洗 → fastText 训练(量化 .ftz) → 评估，已通 |
| BERT v3 训练/评估 `src/model_train_bert.py`、`model_eval_bert.py` | ✅ 微调 bert-base-chinese（分层采样 2 万 × 3 epoch，`--n-per-class 18000` 可全量），产物自包含 `models/bert-v3`，独立 test 1 万 ≈ **92.1%** |
| `app/prediction.py` 三版本分类接口 | ✅ v1 随机森林 `/api/v1`、v2 fastText `/api/v2`、v3 BERT `/api/v3`，单条/批量、GET+POST、懒加载（v3 torch 延迟 import，缺依赖不影响 v1/v2） |
| 接口测试 `tests/test_api.py` | ✅ requests 打真实服务，4/4 通过 |
| 模型效果 | ✅ v2 fastText 独立 test 10 000 条约 90.3%；v3 BERT（2 万采样微调）独立 test 约 92.1%，v3 最优 |
| Docker + Nginx 多副本部署 | ✅ 三副本，Nginx `least_conn` 加权，`docker compose up -d --build` |
| Gunicorn 配置 | ✅ `deploy/gunicorn.conf.py`，worker 数可用 `GUNICORN_WORKERS` 覆盖 |
| 压测脚本 | ✅ `scripts/load_test.py`，输出 QPS、P50/P95/P99 与错误率 |
| 模型回归门禁 | ✅ `scripts/eval_gate.py`，准确率低于阈值返回非零退出码 |
| 模型版本归档 | ✅ `scripts/promote_model.py` 与 `model_registry.json` |
| 鉴权 / 数据库 | 未启用，演示版使用内存与静态数据，应用工厂已预留钩子 |

## 八点五、部署、压测与门禁

### 多副本部署

`docker compose up -d --build` 会启动 `app1`、`app2`、`app3` 三个副本，
Nginx 用 `least_conn` 做负载均衡，`app1` 权重为 2。任一副本健康检查失败时，
`proxy_next_upstream` 会把请求转到其他副本。

```bash
docker compose up -d --build
docker compose ps
curl http://127.0.0.1/
```

默认镜像只装 v1/v2 依赖，容器内提供随机森林与 fastText 两个版本。需要容器内跑
v3 BERT 时，构建加 `--build-arg INSTALL_BERT=1`，会额外安装 torch 和 transformers，
镜像体积与构建时间都会明显增加。

### 压测

```bash
python scripts/load_test.py --url http://127.0.0.1/api/v2/classify \
    --concurrency 32 --duration 60
```

脚本会先预热，再按固定并发压测，报告写入 `reports/`。这是封闭式压测，
并发数固定，不等价于真实流量。压测建议用 v2 fastText，BERT 单 worker
内存约 400MB，副本数要按机器内存控制。

2026-11-10 在本机 Docker Desktop 上的实测结果，v2 fastText，并发 32：

| 部署 | 请求数 | QPS | P50 | P95 | P99 | 错误率 |
|---|---|---|---|---|---|---|
| 单副本 | 8359 | 415.5 | 38.4ms | 93.4ms | 135.6ms | 0.01% |
| 三副本 + Nginx least_conn | 15472 | 502.0 | 54.7ms | 90.1ms | 113.2ms | 0% |

三副本把 P99 从 135.6ms 压到 113.2ms，QPS 提升约 21%。P50 比单副本高，
是因为经过一层 Nginx 转发。单副本那次有 1 个错误，出现在停掉另外两个
副本的瞬间。

### 回归门禁

```bash
python scripts/eval_gate.py --report models/bert-v3/eval_report.txt --min-accuracy 0.915
```

准确率低于阈值时返回非零退出码，接进训练流水线可以拦住效果回退的模型。

### 模型版本

```bash
python scripts/promote_model.py --version v3-20261110 --model models/bert-v3 \
    --accuracy 0.9212 --macro-f1 0.9215
```

归档到 `models/versions/<版本>/`，并把 `model_registry.json` 的 `current` 指向新版本。

## 九、配置说明

- **训练侧配置**：`src/config.py` 中的 `Config`（路径、超参）。
- **服务侧配置**：`app/config.py` 中的 `config_map`，按环境区分 `development` / `production` / `test`;`SECRET_KEY`、`DATABASE_URL` 等敏感项通过环境变量注入（生产环境禁止使用代码中的兜底默认值）。

---

Author： 艾力
