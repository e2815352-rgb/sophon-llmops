"""
API 层测试(tests/test_api.py):requests 打真实服务版

对运行中的 HTTP 服务做集成测试(requests,不依赖 Flask test_client)。
保留模板给出的四个用例:
    test_index            首页 GET /
    test_classify_valid   合法文本分类(GET + POST)
    test_classify_invalid_1  完全不带文本参数
    test_classify_invalid_2  text 为空串 / 纯空白

运行前准备(顺序执行):
    1. 训练导出模型:  python run_pipeline.py
    2. 启动在线服务:  python wsgi.py        # 默认 127.0.0.1:5000

约定:
    * BASE_URL 默认 http://127.0.0.1:5000(本项目在线服务 wsgi.py 的端口);
      需要指向其它地址时用环境变量覆盖:
          API_BASE_URL=http://127.0.0.1:8000 python -m pytest tests/test_api.py -v
    * wsgi.py(5000,create_app)自带根路径首页 '/',test_index 会直接校验;
      如需指向其它地址(如判分服务在 8000),用环境变量 API_BASE_URL 覆盖。
    * 服务未启动 / 连接失败时,用例给出中文提示,而非一长串 urllib3 堆栈。

Author: 骆昊
Version: 0.0.1
"""
import os
import re

import requests

# 本项目在线服务(wsgi.py)默认端口 5000;可用环境变量 API_BASE_URL 覆盖
BASE_URL = os.environ.get('API_BASE_URL', 'http://127.0.0.1:5000').rstrip('/')

# 请求统一超时(真实模型首次加载较慢,给足时间)
_TIMEOUT = 30


def _short_reason(exc) -> str:
    """把连接/超时异常压成一行简短可读的原因(避免整串 urllib3 文本)。"""
    text = str(exc)
    host = re.search(r"host='([^']+)', port=(\d+)", text)
    target = f'{host.group(1)}:{host.group(2)}' if host else '目标服务'
    win_err = re.search(r'WinError \d+[^)\]" ]*', text)
    extra = f'({win_err.group(0).strip()})' if win_err else f'({type(exc).__name__})'
    return f'{target} 无法建立连接 {extra}'


def _request(method: str, path: str, **kwargs):
    """对 BASE_URL 发起请求;连接失败 / 超时时抛出带中文指引的错误。"""
    url = f'{BASE_URL}{path}'
    try:
        return requests.request(method, url, timeout=_TIMEOUT, **kwargs)
    except requests.exceptions.ConnectionError as exc:
        raise AssertionError(
            f'无法连接 {url} —— 请先启动在线服务再跑测试。\n'
            f'   启动: python run_pipeline.py && python wsgi.py\n'
            f'   端口: 默认 5000;若服务起在别处,请设环境变量 API_BASE_URL 指向它。\n'
            f'   底层原因: {_short_reason(exc)}'
        ) from None
    except requests.exceptions.Timeout as exc:
        raise AssertionError(
            f'请求 {url} 超时(>{_TIMEOUT}s) —— 服务是否已就绪?模型首次加载可能偏慢。\n'
            f'   底层原因: {_short_reason(exc)}'
        ) from None


def _get(path, **kwargs):
    """对 BASE_URL 发起 GET。"""
    return _request('GET', path, **kwargs)


def _post(path, **kwargs):
    """对 BASE_URL 发起 POST。"""
    return _request('POST', path, **kwargs)


def _assert_classify_item(item: dict) -> None:
    """校验单个分类结果的字段与内部一致性(不依赖具体类别清单)。"""
    for key in ('text', 'label', 'category', 'confidence', 'top5'):
        assert key in item, f'结果缺少字段: {key}'
    assert isinstance(item['label'], int) and item['label'] >= 0
    assert isinstance(item['category'], str) and item['category']
    assert 0.0 <= item['confidence'] <= 1.0
    top5 = item['top5']
    assert isinstance(top5, list) and top5 and len(top5) <= 5
    assert top5[0]['label'] == item['label']          # 首位即整体最优类别
    confidences = [entry['confidence'] for entry in top5]
    assert all(confidences[i] >= confidences[i + 1]   # 置信度降序
               for i in range(len(confidences) - 1))


def test_index():
    """首页 GET / 应可达并返回非空 HTML 页面。"""
    resp = _get('/')
    assert resp.status_code == 200
    assert resp.text, '首页响应体不应为空'
    assert resp.headers.get('Content-Type', '').startswith('text/html')


def test_classify_valid():
    """合法短文本:GET 与 POST 均应返回 200 及完整分类结果。"""
    # GET ?text=...
    get_text = '国足今晚客场迎战日本'
    resp = _get('/api/v1/classify', params={'text': get_text})
    assert resp.status_code == 200
    body = resp.json()
    assert body.get('code') == 200
    data = body.get('data')
    assert isinstance(data, dict)
    assert data['text'] == get_text                    # text 原样回显
    _assert_classify_item(data)

    # POST {"text": ...}
    post_text = '上海新房今日开盘八折'
    resp = _post('/api/v1/classify', json={'text': post_text})
    assert resp.status_code == 200
    data = resp.json()['data']
    assert data['text'] == post_text
    _assert_classify_item(data)


def test_classify_invalid_1():
    """完全不提供文本参数:GET 不带参数 / POST 空 body,应返回 400。"""
    resp = _get('/api/v1/classify')
    assert resp.status_code == 400
    assert resp.json().get('code') == 400

    resp = _post('/api/v1/classify', json={})
    assert resp.status_code == 400
    assert resp.json().get('code') == 400


def test_classify_invalid_2():
    """text 为空串或纯空白:应返回 400。"""
    for blank in ('', '   '):
        resp = _post('/api/v1/classify', json={'text': blank})
        assert resp.status_code == 400
        assert resp.json().get('code') == 400

    resp = _get('/api/v1/classify', params={'text': '   '})
    assert resp.status_code == 400
    assert resp.json().get('code') == 400
