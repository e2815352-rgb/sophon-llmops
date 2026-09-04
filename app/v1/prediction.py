"""
predict - API 接口实现:接入训练好的文本分类模型做在线推理

提供:
    GET / POST /api/v1/classify         单条分类(新闻短文本 -> 频道类别)
    POST      /api/v1/classify/batch    批量分类

内部复用 src.utils.preprocess_text(清洗 + jieba 分词 + 去停用词),
与训练/CLI 走同一链路;模型为进程级懒加载(joblib Pipeline),
首次请求加载一次、之后复用,避免 78MB 模型拖慢应用启动。

Author: 骆昊
Version: 0.0.1
"""
import threading

import joblib
from flask import Blueprint, current_app, request

from src.utils import preprocess_text

# 创建蓝图对象
model_bp = Blueprint('models', __name__, url_prefix='/api/v1')

# 进程级模型缓存(懒加载)
_pipeline = None
_class_names = []
_cache_key = None
_load_lock = threading.Lock()

# 每个文本返回概率最高的前几个类别
_TOP_N = 5


class ModelNotReadyError(RuntimeError):
    """模型文件 / 类别清单缺失等加载失败;message 直接回显给调用方。"""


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
    """懒加载管道与类别清单,返回 (pipeline, class_names)。

    以 (MODEL_PATH, CLASS_FILE_PATH) 为缓存键;配置变更或类别文件缺失时
    会触发重新加载 / 抛出 ModelNotReadyError 引导先运行离线流水线。
    """
    global _pipeline, _class_names, _cache_key

    model_path = current_app.config['MODEL_PATH']
    class_path = current_app.config['CLASS_FILE_PATH']
    cache_key = (str(model_path), str(class_path))

    # 快速路径:已加载且路径未变
    if _pipeline is not None and _cache_key == cache_key:
        return _pipeline, _class_names

    with _load_lock:                      # 并发首请求只加载一次
        if _pipeline is not None and _cache_key == cache_key:
            return _pipeline, _class_names
        if not model_path.exists():
            raise ModelNotReadyError(
                f'模型文件不存在: {model_path}。'
                '请先在项目根目录运行 python run_pipeline.py 训练导出模型。'
            )
        pipeline = joblib.load(model_path)
        names = _load_class_names(class_path)
        n_classes = len(pipeline.classes_)
        if len(names) < n_classes:        # 类别清单缺失时退化为编号命名
            names += [f'label-{i}' for i in range(len(names), n_classes)]
        _pipeline, _class_names, _cache_key = pipeline, names, cache_key
        return _pipeline, _class_names


def _predict_one(pipeline, names, text) -> dict:
    """清洗分词 -> 预测,返回可直接 JSON 序列化的单条结果(含 Top-N)。"""
    cleaned = preprocess_text(text)
    proba = pipeline.predict_proba([cleaned])[0]
    order = proba.argsort()[::-1][:_TOP_N]
    top5 = [{'label': int(i), 'category': names[int(i)],
             'confidence': float(proba[i])} for i in order]
    best = int(order[0])
    return {
        'text': text,
        'label': best,
        'category': names[best],
        'confidence': float(proba[best]),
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
        pipeline, names = _load_model()
    except ModelNotReadyError as exc:
        return {'code': 500, 'message': str(exc)}, 500
    return {'code': 200, 'message': 'success',
            'data': _predict_one(pipeline, names, text)}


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
        pipeline, names = _load_model()
    except ModelNotReadyError as exc:
        return {'code': 500, 'message': str(exc)}, 500
    data = [{'index': index, **_predict_one(pipeline, names, text)}
            for index, text in enumerate(texts)]
    return {'code': 200, 'message': 'success', 'data': data}
