# 投满分 · 今日头条短文本多分类项目

> 面向今日头条推荐场景的短文本自动分类项目（把新闻 / 资讯短文本自动分到对应频道，再“投递”进各自的推荐流）。

---

## 一、项目背景

字节跳动旗下产品线众多，其中**抖音**与**今日头条**是最大的两张王牌，分别代表"基于短视频的推荐"与"基于短文本的推荐"，背后融合了 CV、NLP、推荐系统、大数据等多个领域的技术。以今日头条为例：用户在大量资讯中，必然对某些类别更感兴趣（如男生的历史、军事、足球;女生的财经、八卦、美妆）。如果能主动把用户更感兴趣的类别筛选出来并做推荐阅读，点击量、订阅量、付费量都会明显增长。因此，在今日头条 App 的推荐系统模块中，需要内嵌一个子任务：**将短文本自动多分类，并像"投递"一样把内容送到对应的"频道 / 推荐流"中**。"投满分"项目正是这一功能子集——它只负责完成新闻、资讯等短文本的多分类。

## 二、功能概述

本项目采用经典的 **离线训练 + 在线推理** 分离架构：

- **离线侧**：对原始语料做清洗、预处理，训练文本分类模型并导出产物。
- **在线侧**：以 Flask 提供 HTTP 服务，接收短文本，返回其所属频道类别。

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

数据为今日头条渠道的新闻标题（短文本）语料，位于 `data/raw/` 下，`\t` 分隔，一行一条：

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
chengdu_q3_tmf/
├── run_pipeline.py        # 离线训练流水线入口（编排 Step1~3）
├── wsgi.py                # Web 服务启动入口（gunicorn 可挂载 wsgi:app）
├── requirements.txt       # Python 依赖(v1/v2;判分环境所需的最小集)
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

另有浏览器交互演示页（默认走 v2 fastText 模型，支持单条与批量）：打开 `http://127.0.0.1:5000/ui` 即可使用。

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
| 判分用例 `tests/test_api.py` | ✅ requests 打真实服务，4/4 通过 |
| 模型效果 | ✅ v2 fastText 独立 test 10 000 条约 90.3%；v3 BERT（2 万采样微调）独立 test 约 92.1%，v3 最优 |
| 鉴权 / 数据库 / Docker / Nginx 生产部署 | 规划中，按课程需要再接入（应用工厂已预留钩子） |

## 九、配置说明

- **训练侧配置**：`src/config.py` 中的 `Config`（路径、超参）。
- **服务侧配置**：`app/config.py` 中的 `config_map`，按环境区分 `development` / `production` / `test`;`SECRET_KEY`、`DATABASE_URL` 等敏感项通过环境变量注入（生产环境禁止使用代码中的兜底默认值）。

---

Author： 骆昊（jackfrued）
