"""
predict - 加载训练好的模型，对单条新标题做分类预测（CLI 工具）

用法（项目根目录，缺省模型 = v2 fastText，与旧版行为一致）：
    1) 直接传标题预测（可 -m 选版本）：
        PYTHONIOENCODING=utf-8 python -m src.predict "上海新房今日开盘8折"
        PYTHONIOENCODING=utf-8 python -m src.predict -m v3 "国足今晚客场迎战日本"
    2) 不带标题进入交互模式：输入一行预测一行，输入空行退出。

模型与处理链：
    v2 —— models/text-clf-model.ftz(fastText 量化版,与在线接口同一份),
         走 preprocess_text(清洗 + jieba 分词 + 去停用词) → fasttext.predict(k=5)。
    v3 —— models/bert-v3(bert-base-chinese 微调,自包含目录),
         文本仅 strip 后原样送 tokenizer(按字建模,不经 jieba);
         CLI 内对 torch/transformers 惰性 import,缺依赖时给安装提示。
两者输出与 HTTP 接口一致的 label/category/confidence/top5。

Author: 艾力
Version: 0.1.0
"""
import argparse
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

_MODEL_DIR_V3 = Config.bert_model_dir
# v3 推理所需模型/分词器/设备,首次用到才 import torch(与在线接口同策略)
_V3_STATE = {'libs': None, 'net': None, 'tok': None, 'dev': 'cpu'}


def _class_names() -> list:
    """类别清单：每行一个英文名，行号即类别编号。"""
    return [line.strip() for line in Config.class_file.open(encoding='utf-8')
            if line.strip()][:10]


def classify_v2(model, names: list, text: str) -> dict:
    """清洗分词 → fastText 预测，返回 {label, category, confidence, top5}。"""
    cleaned = preprocess_text(text)
    if not cleaned:
        return None
    labels_arr, proba_arr = model.predict([cleaned], k=_TOP_N)
    # 该构建 predict(k>1) 的 prob 是 top1 概率的广播,只采信 top1(真实);非首项置信度置 0
    best_confidence = min(float(proba_arr[0][0]), 1.0)  # 强信号时可能 1.0000…,截到 1.0
    top5 = []
    for rank, label in enumerate(labels_arr[0]):
        index = int(label.replace('__label__', ''))
        top5.append({'label': index, 'category': names[index],
                     'confidence': best_confidence if rank == 0 else 0.0})
    return {'label': top5[0]['label'], 'category': top5[0]['category'],
            'confidence': top5[0]['confidence'], 'top5': top5}


def classify_v3(names: list, text: str) -> dict:
    """BERT 预测:v3 目录自包含(含 tokenizer),文本仅 strip,返回结构与 v2 一致。"""
    if not text.strip():
        return None
    if _V3_STATE['libs'] is None:
        try:
            import torch  # noqa: F401
            from transformers import (AutoModelForSequenceClassification,
                                      AutoTokenizer)  # noqa: F401
        except ImportError:
            sys.exit('v3(BERT)需要 torch + transformers,请先执行: '
                     'pip install -r requirements-bert.txt')
        _V3_STATE['libs'] = dict(torch=torch,
                                 AutoModelForSequenceClassification=
                                 AutoModelForSequenceClassification,
                                 AutoTokenizer=AutoTokenizer)
        _V3_STATE['dev'] = ('cuda' if torch.cuda.is_available() else 'cpu')
        _V3_STATE['net'] = AutoModelForSequenceClassification.from_pretrained(
            str(_MODEL_DIR_V3)).to(_V3_STATE['dev']).eval()
        _V3_STATE['tok'] = AutoTokenizer.from_pretrained(str(_MODEL_DIR_V3))
    torch = _V3_STATE['libs']['torch']
    net, tok, dev = _V3_STATE['net'], _V3_STATE['tok'], _V3_STATE['dev']
    enc = tok(text, max_length=64, truncation=True, padding=True,
              return_tensors='pt')
    enc = {k: v.to(dev) for k, v in enc.items()}
    with torch.no_grad():
        logits = net(**enc).logits
    proba = logits.softmax(dim=-1)[0].cpu().numpy()
    order = proba.argsort()[::-1][:_TOP_N]
    top5 = [{'label': int(i), 'category': names[int(i)],
             'confidence': float(proba[i])} for i in order]
    return {'label': top5[0]['label'], 'category': top5[0]['category'],
            'confidence': top5[0]['confidence'], 'top5': top5}


def _print_result(text: str, r: dict) -> None:
    print(f'\n标题   : {text}')
    if r is None:
        print('(清洗后无可分类内容)')
        return
    print(f'预测   : {r["category"]}  (label={r["label"]})')
    print(f'置信度 : {r["confidence"]:.3f}')
    print('Top5   : ' + ' > '.join(f'{n}({p:.2f})' for n, p in
                                   [(x['category'], x['confidence']) for x in r['top5']]))


def main() -> None:
    parser = argparse.ArgumentParser(description='分类预测 CLI(v2 fastText 默认 / v3 BERT)')
    parser.add_argument('text', nargs='*', help='待分类标题;缺省进入交互模式')
    parser.add_argument('-m', '--model', choices=['v2', 'v3'], default='v2',
                        help='模型版本(默认 v2)')
    args = parser.parse_args()

    names = _class_names()

    if args.model == 'v2':
        print(f'loading model <- {Config.ftz_model_file} ...')
        model = fasttext.load_model(str(Config.ftz_model_file))
    else:
        if not (_MODEL_DIR_V3 / 'config.json').exists():
            sys.exit(f'v3 BERT 模型目录不存在: {_MODEL_DIR_V3}  '
                     '(先运行 python -m src.model_train_bert)')
        print(f'loading model <- {_MODEL_DIR_V3} ...')

    classify = (lambda t: classify_v2(model, names, t)) if args.model == 'v2' \
        else (lambda t: classify_v3(names, t))

    if args.text:                       # 命令行直接给标题
        _print_result(' '.join(args.text), classify(' '.join(args.text)))
        return

    print(f'交互模式({args.model})：输入新闻标题按回车预测，输入空行退出。')
    while True:
        try:
            line = input('> ').strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            break
        r = classify(line)
        if r is None:
            print('  → (清洗后无可分类内容)')
            continue
        print(f'  → {r["category"]} (置信度 {r["confidence"]:.2f})')


if __name__ == '__main__':
    main()
