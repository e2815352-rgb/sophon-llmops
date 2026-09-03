"""
predict - 加载训练好的模型，对单条新标题做分类预测（CLI 工具）

用法（项目根目录）：
    1) 直接传标题预测：
        PYTHONIOENCODING=utf-8 python -m src.predict "上海新房今日开盘8折"
    2) 不带参数进入交互模式：输入一行预测一行，输入空行退出。

内部固定走训练同款处理链：utils.preprocess_text（清洗 + jieba 分词）
→ pipeline.predict。

Author: 骆昊
Version: 0.0.1
"""
import sys

# Windows 控制台默认 GBK，切换到 UTF-8 避免中文乱码
if sys.platform.startswith('win'):
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding='utf-8')

import joblib

from src.config import Config
from src.utils import preprocess_text


def _class_names() -> list:
    """类别清单：每行一个英文名，行号即类别编号。"""
    return [line.strip() for line in Config.class_file.open(encoding='utf-8')
            if line.strip()][:10]


def classify(model, names: list, text: str) -> dict:
    """清洗分词 → 预测，返回 {label, category, confidence, top5}。"""
    cleaned = preprocess_text(text)
    index = model.predict([cleaned])[0]
    proba = model.predict_proba([cleaned])[0]
    top = sorted(zip(names, proba), key=lambda x: -x[1])
    return {
        'label': int(index),
        'category': names[int(index)],
        'confidence': float(proba[int(index)]),
        'top5': top[:5],
    }


def main() -> None:
    print(f'loading model <- {Config.model_file} ...')
    model = joblib.load(Config.model_file)
    names = _class_names()

    if len(sys.argv) > 1:                      # 命令行直接给标题
        text = ' '.join(sys.argv[1:])
        r = classify(model, names, text)
        print(f'\n标题   : {text}')
        print(f'预测   : {r["category"]}  (label={r["label"]})')
        print(f'置信度 : {r["confidence"]:.3f}')
        print('Top5   : ' + ' > '.join(f'{n}({p:.2f})' for n, p in r['top5']))
        return

    print('交互模式：输入新闻标题按回车预测，输入空行退出。')
    while True:
        try:
            text = input('> ').strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            break
        r = classify(model, names, text)
        print(f'  → {r["category"]} (置信度 {r["confidence"]:.2f})')


if __name__ == '__main__':
    main()
