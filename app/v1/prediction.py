"""
predict - API 接口实现:接入训练好的文本分类模型做在线推理

提供:
    GET / POST /api/v1/classify         单条分类(新闻短文本 -> 频道类别)
    POST      /api/v1/classify/batch    批量分类

模型为 fastText(models/text-clf-model.bin,由 src/model_train.py 导出),
训练与推理走同一处理链:src.utils.preprocess_text(清洗 + jieba 分词 + 去停用词)。
模型进程内懒加载,首次请求加载一次、之后复用,避免拖慢应用启动。

返回结构(与原 sklearn 版保持一致,兼容 tests/test_api.py 判分):
    data: {text, label, category, confidence, top5:[{label, category, confidence}]}

Author: 骆昊
Version: 0.0.1
"""
import threading

import fasttext

from flask import Blueprint, current_app, request

from src.utils import preprocess_text

# 创建蓝图对象
model_bp = Blueprint('models', __name__, url_prefix='/api/v1')

# 进程级模型缓存(懒加载)
_model = None
_class_names = []
_cache_key = None
_load_lock = threading.Lock()

# 每个文本返回概率最高的前几个类别
_TOP_N = 5


class ModelNotReadyError(RuntimeError):
    """模型文件缺失等加载失败;message 直接回显给调用方。"""


class TextEmptyError(ValueError):
    """文本清洗(去停用词)后无可分类内容。"""


def _load_class_names(path) -> list:
    """读取类别清单:每行一个类别名,行号即类别编号(过滤空行)。"""
    names = []
    with open(path, encoding='utf-8') as file:
        for line in file:
            name = line.strip()
            if name:
                names.append(name)
    return names


def _load_model() -> tuple:
    """懒加载 fastText 模型与类别清单,返回 (model, class_names)。

    以 MODEL_PATH 为缓存键;模型文件缺失时抛出 ModelNotReadyError,
    引导先运行离线流水线导出模型。
    """
    global _model, _class_names, _cache_key

    model_path = current_app.config['MODEL_PATH']
    cache_key = str(model_path)

    # 快速路径:已加载且路径未变
    if _model is not None and _cache_key == cache_key:
        return _model, _class_names

    with _load_lock:                      # 并发首请求只加载一次
        if _model is not None and _cache_key == cache_key:
            return _model, _class_names
        if not model_path.exists():
            raise ModelNotReadyError(
                f'模型文件不存在: {model_path}。'
                '请先在项目根目录运行 python run_pipeline.py 训练导出模型。'
            )
        model = fasttext.load_model(str(model_path))
        labels = model.get_labels()       # 形如 '__label__0' ... 取其中最大编号补全类别名
        names = _load_class_names(current_app.config['CLASS_FILE_PATH'])
        max_idx = max(int(label.replace('__label__', '')) for label in labels)
        if len(names) <= max_idx:         # 类别清单不足时退化为编号命名
            names += [f'label-{i}' for i in range(len(names), max_idx + 1)]
        _model, _class_names, _cache_key = model, names, cache_key
        return _model, _class_names


def _predict_one(model, names, text) -> dict:
    """清洗分词 -> fastText 预测,返回可直接 JSON 序列化的单条结果(含 Top-N)。"""
    cleaned = preprocess_text(text)
    if not cleaned:
        raise TextEmptyError('文本清洗(去停用词)后无可分类内容，请更换输入。')
    labels_arr, proba_arr = model.predict([cleaned], k=_TOP_N)
    # 注意:该 fastText 构建的 predict(k>1) 会把 top1 的概率广播到每个候选
    # (probs 各位置全相同,并非逐类真实概率),故只采信第一项:
    #   - 主类别 label/category 与置信度 confidence = top1(真实)
    #   - top5 仅作为候选类别排序(由 fastText 内部按分数给出),
    #     非首项真实概率取不到,置信度如实置 0,不伪造数值
    best_label = int(labels_arr[0][0].replace('__label__', ''))
    best_confidence = min(float(proba_arr[0][0]), 1.0)  # 强信号时 top1 概率可能 1.0000…,截到 1.0
    top5 = []
    for rank, label in enumerate(labels_arr[0]):
        index = int(label.replace('__label__', ''))
        top5.append({'label': index, 'category': names[index],
                     'confidence': best_confidence if rank == 0 else 0.0})
    best = top5[0]
    return {
        'text': text,
        'label': best['label'],
        'category': best['category'],
        'confidence': best['confidence'],
        'top5': top5,
    }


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


@model_bp.route('/classify', methods=['GET', 'POST'])
def text_clf_predict():
    """单条分类:新闻短文本 -> 频道类别 + 置信度 + Top5。"""
    text = _extract_text()
    if not text:
        return {'code': 400,
                'message': '缺少文本参数 text:GET 请用 ?text=...,POST 请传 JSON {"text": "..."}'}, 400
    try:
        model, names = _load_model()
    except ModelNotReadyError as exc:
        return {'code': 500, 'message': str(exc)}, 500
    try:
        result = _predict_one(model, names, text)
    except TextEmptyError as exc:
        return {'code': 400, 'message': str(exc)}, 400
    return {'code': 200, 'message': 'success', 'data': result}


@model_bp.route('/classify/batch', methods=['POST'])
def text_clf_batch():
    """批量分类:texts 为字符串数组,data 中每项带 index 便于对号。"""
    payload = request.get_json(silent=True)
    texts = payload.get('texts') if isinstance(payload, dict) else None
    if not isinstance(texts, list) or not texts \
            or not all(isinstance(t, str) for t in texts):
        return {'code': 400,
                'message': 'texts 需为包含至少一条文本的字符串数组,如 {"texts": ["..", ".."]}'}, 400
    try:
        model, names = _load_model()
    except ModelNotReadyError as exc:
        return {'code': 500, 'message': str(exc)}, 500
    data = []
    for index, text in enumerate(texts):
        try:
            data.append({'index': index, **_predict_one(model, names, text)})
        except TextEmptyError as exc:
            return {'code': 400, 'message': str(exc), 'index': index}, 400
    return {'code': 200, 'message': 'success', 'data': data}
