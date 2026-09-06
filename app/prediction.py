"""
predict - API 接口实现:同一套分类服务提供两个模型版本

    v1 —— 随机森林(TF-IDF + RandomForest,models/text-clf-model.pkl)
        GET / POST /api/v1/classify         单条分类
        POST      /api/v1/classify/batch    批量分类
    v2 —— fastText(量化版,models/text-clf-model.ftz,test 约 90%)
        GET / POST /api/v2/classify         单条分类
        POST      /api/v2/classify/batch    批量分类

两个版本共用同一处理链:src.utils.preprocess_text(清洗 + jieba 分词 + 去停用词),
返回结构完全一致,便于调用方按版本切换:
    data: {text, label, category, confidence, top5:[{label, category, confidence}]}

两类模型均进程内懒加载,首次请求各加载一次、之后复用。

v1(随机森林)的概率来自 predict_proba,Top-N 逐项为真实置信度;
v2(fastText)的 predict(k>1) 概率会广播 top1,故只采信 top1 为真实置信度,
top5 其余候选置信度置 0(见 _top_v2 注释)。

Author: 骆昊
Version: 0.0.1
"""
import threading

import fasttext
import joblib

from flask import Blueprint, current_app, request

from src.utils import preprocess_text

# 进程级模型缓存(懒加载),v1 / v2 各自独立
_V1 = {'model': None, 'names': [], 'key': None, 'lock': threading.Lock()}
_V2 = {'model': None, 'names': [], 'key': None, 'lock': threading.Lock()}

# 每个文本返回概率最高的前几个类别
_TOP_N = 5

ERROR_TEXT = ('缺少文本参数 text:GET 请用 ?text=...,POST 请传 JSON {{"text": "..."}}')
ERROR_TEXTS = ('texts 需为包含至少一条文本的字符串数组,如 {{"texts": ["..", ".."]}}')
ERROR_EMPTY = '文本清洗(去停用词)后无可分类内容，请更换输入。'


class ModelNotReadyError(RuntimeError):
    """模型文件缺失等加载失败;message 直接回显给调用方。"""


class TextEmptyError(ValueError):
    """文本清洗(去停用词)后无可分类内容。"""


def _class_names(path) -> list:
    """读取类别清单:每行一个类别名,行号即类别编号(过滤空行)。"""
    return [line.strip() for line in open(path, encoding='utf-8') if line.strip()]


def _load_v1() -> tuple:
    """懒加载 v1:随机森林 joblib pipeline + 类别清单,返回 (pipeline, class_names)。"""
    bucket = _V1
    model_path = current_app.config['MODEL_PATH_V1']
    key = str(model_path)
    if bucket['model'] is not None and bucket['key'] == key:
        return bucket['model'], bucket['names']
    with bucket['lock']:
        if bucket['model'] is not None and bucket['key'] == key:
            return bucket['model'], bucket['names']
        if not model_path.exists():
            raise ModelNotReadyError(
                f'v1 随机森林模型文件不存在: {model_path}。'
                '请保留或重新训练 models/text-clf-model.pkl。'
            )
        pipeline = joblib.load(model_path)
        names = _class_names(current_app.config['CLASS_FILE_PATH'])
        n_classes = len(pipeline.classes_)
        if len(names) < n_classes:
            names += [f'label-{i}' for i in range(len(names), n_classes)]
        bucket.update(model=pipeline, names=names, key=key)
        return bucket['model'], bucket['names']


def _load_v2() -> tuple:
    """懒加载 v2:fastText 量化模型 + 类别清单,返回 (model, class_names)。"""
    bucket = _V2
    model_path = current_app.config['MODEL_PATH_V2']
    key = str(model_path)
    if bucket['model'] is not None and bucket['key'] == key:
        return bucket['model'], bucket['names']
    with bucket['lock']:
        if bucket['model'] is not None and bucket['key'] == key:
            return bucket['model'], bucket['names']
        if not model_path.exists():
            raise ModelNotReadyError(
                f'v2 fastText 模型文件不存在: {model_path}。'
                '请先运行 python run_pipeline.py 训练导出 .ftz。'
            )
        model = fasttext.load_model(str(model_path))
        names = _class_names(current_app.config['CLASS_FILE_PATH'])
        labels = model.get_labels()       # 形如 '__label__0' ...
        max_idx = max(int(label.replace('__label__', '')) for label in labels)
        if len(names) <= max_idx:
            names += [f'label-{i}' for i in range(len(names), max_idx + 1)]
        bucket.update(model=model, names=names, key=key)
        return bucket['model'], bucket['names']


def _top_v1(pipeline, names, cleaned) -> list:
    """v1 随机森林:predict_proba 取 Top-N,逐项为真实置信度。"""
    proba = pipeline.predict_proba([cleaned])[0]
    order = proba.argsort()[::-1][:_TOP_N]
    return [{'label': int(i), 'category': names[int(i)],
             'confidence': float(proba[i])} for i in order]


def _top_v2(model, names, cleaned) -> list:
    """v2 fastText:见模块注释,predict(k>1) 概率广播,只采信 top1,候选置信度置 0。"""
    labels_arr, proba_arr = model.predict([cleaned], k=_TOP_N)
    best_confidence = min(float(proba_arr[0][0]), 1.0)  # 强信号可能 1.0000…
    top = []
    for rank, label in enumerate(labels_arr[0]):
        index = int(label.replace('__label__', ''))
        top.append({'label': index, 'category': names[index],
                    'confidence': best_confidence if rank == 0 else 0.0})
    return top


def _item(text: str, top: list) -> dict:
    """由 top 候选列表组装单条返回结果。"""
    best = top[0]
    return {'text': text, 'label': best['label'], 'category': best['category'],
            'confidence': best['confidence'], 'top5': top}


def _extract_text():
    """GET 取 ?text=,POST 取 JSON body 的 text 字段;缺失 / 空返回 None。"""
    if request.method == 'GET':
        text = request.args.get('text', '')
    else:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return None
        text = payload.get('text', '')
    text = text.strip() if isinstance(text, str) else ''
    return text or None


def _extract_texts() -> list:
    """POST body 的 texts(字符串数组);不合法返回 None。"""
    payload = request.get_json(silent=True)
    texts = payload.get('texts') if isinstance(payload, dict) else None
    if not isinstance(texts, list) or not texts \
            or not all(isinstance(t, str) for t in texts):
        return None
    return texts


def _version_views(loader, top_fn):
    """为某一模型版本生成 (单条处理器, 批量处理器) 闭包。"""
    def single():
        text = _extract_text()
        if not text:
            return {'code': 400, 'message': ERROR_TEXT}, 400
        try:
            model, names = loader()
        except ModelNotReadyError as exc:
            return {'code': 500, 'message': str(exc)}, 500
        cleaned = preprocess_text(text)
        if not cleaned:
            return {'code': 400, 'message': ERROR_EMPTY}, 400
        return {'code': 200, 'message': 'success',
                'data': _item(text, top_fn(model, names, cleaned))}

    def batch():
        texts = _extract_texts()
        if texts is None:
            return {'code': 400, 'message': ERROR_TEXTS}, 400
        try:
            model, names = loader()
        except ModelNotReadyError as exc:
            return {'code': 500, 'message': str(exc)}, 500
        data = []
        for index, text in enumerate(texts):
            cleaned = preprocess_text(text)
            if not cleaned:
                return {'code': 400, 'message': ERROR_EMPTY, 'index': index}, 400
            data.append({'index': index, **_item(text, top_fn(model, names, cleaned))})
        return {'code': 200, 'message': 'success', 'data': data}

    return single, batch


# 每个版本一个蓝图
model_v1_bp = Blueprint('models_v1', __name__, url_prefix='/api/v1')
model_v2_bp = Blueprint('models_v2', __name__, url_prefix='/api/v2')

_v1_single, _v1_batch = _version_views(_load_v1, _top_v1)
model_v1_bp.add_url_rule('/classify', view_func=_v1_single, methods=['GET', 'POST'])
model_v1_bp.add_url_rule('/classify/batch', view_func=_v1_batch, methods=['POST'])

_v2_single, _v2_batch = _version_views(_load_v2, _top_v2)
model_v2_bp.add_url_rule('/classify', view_func=_v2_single, methods=['GET', 'POST'])
model_v2_bp.add_url_rule('/classify/batch', view_func=_v2_batch, methods=['POST'])
