"""
predict - 加载训练好的模型，对单条新标题做分类预测（CLI 工具）

用法（项目根目录）：
    1) 直接传标题预测：
        PYTHONIOENCODING=utf-8 python -m src.predict "上海新房今日开盘8折"
    2) 不带参数进入交互模式：输入一行预测一行，输入空行退出。

模型为 models/text-clf-model.ftz（fastText 量化版，与在线接口同一份）。
内部固定走训练同款处理链：utils.preprocess_text（清洗 + jieba 分词）
→ fasttext.predict(k=5)，输出与 HTTP 接口一致的 label/category/confidence/top5。

Author: 骆昊
Version: 0.0.1
"""
import sys

# Windows 控制台默认 GBK，切换到 UTF-8 避免中文乱码
if sys.platform.startswith('win'):
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding='utf-8')

import fasttext

from src.config import Config
from src.utils import preprocess_text

# 与在线接口一致：每个文本返回概率最高的前几个类别
_TOP_N = 5


def _class_names() -> list:
    """类别清单：每行一个英文名，行号即类别编号。"""
    return [line.strip() for line in Config.class_file.open(encoding='utf-8')
            if line.strip()][:10]


def classify(model, names: list, text: str) -> dict:
    """清洗分词 → fastText 预测，返回 {label, category, confidence, top5}。"""
    cleaned = preprocess_text(text)
    if not cleaned:
        return None
    labels_arr, proba_arr = model.predict([cleaned], k=_TOP_N)
    # 与 app/v1/prediction.py 一致:该构建 predict(k>1) 的 prob 是 top1 概率的广播,
    # 只采信 top1(真实);top5 仅作候选排序,非首项置信度如实置 0
    best_label = int(labels_arr[0][0].replace('__label__', ''))
    best_confidence = min(float(proba_arr[0][0]), 1.0)  # 强信号时 top1 概率可能 1.0000…,截到 1.0
    top5 = []
    for rank, label in enumerate(labels_arr[0]):
        index = int(label.replace('__label__', ''))
        top5.append({'label': index, 'category': names[index],
                     'confidence': best_confidence if rank == 0 else 0.0})
    return {'label': top5[0]['label'], 'category': top5[0]['category'],
            'confidence': top5[0]['confidence'], 'top5': top5}


def main() -> None:
    print(f'loading model <- {Config.ftz_model_file} ...')
    model = fasttext.load_model(str(Config.ftz_model_file))
    names = _class_names()

    if len(sys.argv) > 1:                      # 命令行直接给标题
        text = ' '.join(sys.argv[1:])
        r = classify(model, names, text)
        if r is None:
            print(f'\n标题   : {text}\n(清洗后无可分类内容)')
            return
        print(f'\n标题   : {text}')
        print(f'预测   : {r["category"]}  (label={r["label"]})')
        print(f'置信度 : {r["confidence"]:.3f}')
        print('Top5   : ' + ' > '.join(f'{n}({p:.2f})' for n, p in
                                       [(x['category'], x['confidence']) for x in r['top5']]))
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
        if r is None:
            print('  → (清洗后无可分类内容)')
            continue
        print(f'  → {r["category"]} (置信度 {r["confidence"]:.2f})')


if __name__ == '__main__':
    main()
