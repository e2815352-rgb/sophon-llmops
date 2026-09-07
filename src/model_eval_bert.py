"""
model_eval_bert - 评估微调后的 BERT(v3) 分类模型

加载 models/bert-v3/(自包含:config + safetensors + tokenizer),
在模型从未见过的 data/raw/tmf_test.txt(1 万条)上做分类评估,
输出整体准确率与逐类 precision/recall/F1,并与 v2 fastText(≈90.3%) 对比;
报告同时落盘到 <模型目录>/eval_report.txt(UTF-8),便于留档。

运行方式(项目根目录,在 chengdu_q3_tmf 环境跑,CPU 即可):
    python -m src.model_eval_bert [--model models/bert-v3]

Author: 骆昊
Version: 0.1.0
"""
import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
if sys.platform.startswith('win'):
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding='utf-8')

from src.config import Config

os_env_ok = True  # 推理不下载,无需 hf 镜像环境变量;但确保 HF_HOME 指向项目缓存

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sklearn.metrics import accuracy_score, classification_report


def _load_raw(path: Path) -> tuple:
    """读 raw 语料:每行「标题\\t类别编号」,返回 (texts, labels)。"""
    texts, labels = [], []
    with path.open(encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if not line:
                continue
            parts = line.split('\t', 1)
            if len(parts) != 2 or not parts[0].strip():
                continue
            texts.append(parts[0].strip())
            labels.append(int(parts[1]))
    return texts, labels


def _class_names(path: Path) -> list:
    return [line.strip() for line in path.open(encoding='utf-8') if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description='评估 BERT v3 模型')
    parser.add_argument('--model', type=str, default=str(Config.bert_model_dir),
                        help='微调产物目录(自包含)')
    args = parser.parse_args()
    model_dir = Path(args.model)
    if not (model_dir / 'config.json').exists():
        sys.exit(f'模型目录缺少 config.json: {model_dir}  (先跑 model_train_bert)')

    print(f'loading model <- {model_dir} ...')
    start = time.time()
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device).eval()
    print(f'  loaded in {time.time()-start:.1f}s | device={device}')

    print(f'loading test <- {Config.test_raw_file} ...')
    texts, y_true = _load_raw(Config.test_raw_file)
    print(f'test samples: {len(texts)}')

    y_pred = []
    start = time.time()
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            batch = tokenizer(texts[i:i + 64], max_length=64,
                              truncation=True, padding=True,
                              return_tensors='pt').to(device)
            logits = model(**batch).logits
            y_pred.extend(logits.argmax(dim=-1).cpu().tolist())
    print(f'  predicted {len(y_pred)} in {time.time()-start:.1f}s')

    accuracy = accuracy_score(y_true, y_pred)
    names = _class_names(Config.class_file)
    target = names[:10] if len(names) >= 10 else None
    report = classification_report(y_true, y_pred, target_names=target, digits=4)

    acc_head = f'===== test accuracy: {accuracy:.4f} ({accuracy:.2%}) ====='
    print(f'\n{acc_head}')
    print('  (v2 fastText 参考: ~90.3%)\n')
    print(report)

    # 报告落盘到模型目录(与打印一致,UTF-8),正式训练后便于留档/对比
    report_file = model_dir / 'eval_report.txt'
    (model_dir / 'eval_report.txt').write_text(
        '\n'.join([acc_head, '  (v2 fastText 参考: ~90.3%)', '', report]),
        encoding='utf-8')
    print(f'\neval report saved -> {report_file}')


if __name__ == '__main__':
    main()
