"""
model_train_bert - 微调 bert-base-chinese 文本分类模型（v3）

读取 data/raw 的原始标题语料(train)，按类别分层采样 N 条后 tokenize，
用 HuggingFace Trainer 在 CUDA 上微调 AutoModelForSequenceClassification，
把最优 checkpoint 连同 tokenizer 自包含地导出到 models/bert-v3/
（在线服务 from_pretrained 本地目录即可加载，无需再联网下载基座）。

与 v1/v2 不同：喂的是 data/raw 的原文（不经 jieba 空格分词 / 去停用词），
BERT 以字为粒度切分，预分词反而会损失信息。

运行方式（项目根目录，在 chengdu_q3_tmf 环境即可运行；首次会自动经 hf-mirror 拉基座）：
    python -m src.model_train_bert                # 默认: 每类 2000 → 共 2 万,3 epoch
    python -m src.model_train_bert --smoke        # 冒烟: 每类 20, 仅 2 步, 验证链路/显存
    python -m src.model_train_bert --n-per-class 18000   # 全量 18 万

Author: 骆昊
Version: 0.1.0
"""
import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
if sys.platform.startswith('win'):
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding='utf-8')

from src.config import Config

# 必须早于 transformers 的首次 import，使其走 hf-mirror、缓存进项目内 models/hf_cache
os.environ.setdefault('HF_HOME', str(Config.bert_hf_home))
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')   # 镜像不支持 xet 后端，强制普通 HTTP

import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)
from transformers import DataCollatorWithPadding
from datasets import Dataset


def _load_raw(path: Path) -> tuple:
    """读 raw 语料: 每行「标题\\t类别编号」,返回 (texts, labels)。"""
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


def _stratified_sample(texts, labels, n_per_class: int, seed: int) -> tuple:
    """按类别分层采样:每类至多 n_per_class 条,返回 (texts, labels)。"""
    groups = defaultdict(list)
    for t, lb in zip(texts, labels):
        groups[lb].append(t)
    rng = random.Random(seed)
    sampled_t, sampled_lb = [], []
    for lb in sorted(groups):
        pool = groups[lb]
        k = min(n_per_class, len(pool))
        if n_per_class > len(pool):
            print(f'[warn] 类别 {lb} 仅 {len(pool)} 条(< {n_per_class}),取全部')
        for t in rng.sample(pool, k):
            sampled_t.append(t)
            sampled_lb.append(lb)
    return sampled_t, sampled_lb


def _tokenize(tokenizer, texts, max_len: int) -> dict:
    """批量 tokenize(不 padding),返回 {input_ids, attention_mask, ...}。"""
    enc = tokenizer(texts, max_length=max_len, truncation=True, padding=False)
    return {'input_ids': enc['input_ids'], 'attention_mask': enc['attention_mask']}


def _report_lengths(tokenizer, texts, sample=2000) -> None:
    """打印抽样文本的 token 长度分布,辅助判断 max_len 是否够。"""
    lens = [len(t) for t in tokenizer(texts[:sample])['input_ids']]
    print(f'  token 长度(抽样 {len(lens)} 条): max={max(lens)} avg={sum(lens)/len(lens):.1f} '
          f'p95={sorted(lens)[int(len(lens)*0.95)]}')


def _accuracy(eval_pred) -> dict:
    preds, refs = eval_pred
    preds = preds.argmax(axis=-1)
    return {'accuracy': (preds == refs).mean()}


def _save_best(trainer, tokenizer, out_dir: Path) -> None:
    """load_best_model_at_end 已把 best 权重载回 trainer.model,直接整体导出即可。

    不要在此处二次 from_pretrained(best checkpoint):transformers 5.x 的中间
    checkpoint 里 LayerNorm 等参数名可能存为 gamma/beta,与 from_pretrained 重建
    模型期望的 weight/bias 不一致,会触发 missing keys 且权重未真正载回。
    直接用 trainer.save_model 导出 in-memory best,产物可被 from_pretrained 干净加载。
    """
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f'model + tokenizer saved -> {out_dir}')


def main() -> None:
    parser = argparse.ArgumentParser(description='微调 bert-base-chinese(v3)')
    parser.add_argument('--n-per-class', type=int, default=2000,
                        help='每类采样条数(默认 2000 → 共 2 万)')
    parser.add_argument('--max-len', type=int, default=64)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=str, default=str(Config.bert_model_dir))
    parser.add_argument('--smoke', action='store_true',
                        help='冒烟:每类 20 条、2 步、不做 eval')
    parser.add_argument('--resume-from', type=str, default=None,
                        help='从指定 Trainer checkpoint 目录续训(需与训练参数一致)')
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_per_class = 20 if args.smoke else args.n_per_class

    # ---- 数据 ----
    print(f'loading train <- {Config.train_raw_file}')
    texts, labels = _load_raw(Config.train_raw_file)
    texts, labels = _stratified_sample(texts, labels, n_per_class, args.seed)
    print(f'train sampled: {len(texts)} 条(每类约 {n_per_class})')
    print(f'loading valid <- {Config.valid_raw_file}')
    val_texts, val_labels = _load_raw(Config.valid_raw_file)
    print(f'valid: {len(val_texts)} 条')

    # ---- 基座(首次自动下载,已设 hf-mirror) ----
    print(f'loading pretrained <- {Config.bert_base} '
          f'(first run downloads to {Config.bert_hf_home})')
    start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(Config.bert_base)
    model = AutoModelForSequenceClassification.from_pretrained(
        Config.bert_base, num_labels=10)
    print(f'  pretrained ready in {time.time()-start:.1f}s; '
          f'cuda={torch.cuda.is_available()} '
          f'{torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""}')

    _report_lengths(tokenizer, texts)
    train_ds = Dataset.from_dict(
        {**_tokenize(tokenizer, texts, args.max_len), 'label': labels})
    eval_ds = Dataset.from_dict(
        {**_tokenize(tokenizer, val_texts, args.max_len), 'label': val_labels})

    # ---- 训练 ----
    use_fp16 = torch.cuda.is_available()
    output_dir = out_dir.parent / (out_dir.name + '-ckpt')
    ckpt_args = dict(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=0.01,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=1,
        fp16=use_fp16,
        logging_steps=50,
        report_to=[],
        seed=args.seed,
        save_total_limit=2,
    )
    if args.smoke:
        # 冒烟:强制只跑 2 步。注意 v5 默认 max_steps=-1(按 num_train_epochs);
        # 传 0 会在第 1 步后提前终止,故非 smoke 绝不设置该项。
        ckpt_args['max_steps'] = 2
    if not args.smoke:
        ckpt_args.update(
            eval_strategy='steps',
            eval_steps=250,
            save_strategy='steps',
            save_steps=250,
            load_best_model_at_end=True,
            metric_for_best_model='accuracy',
            greater_is_better=True,
        )
    training_args = TrainingArguments(**ckpt_args)
    print(f'preparing Trainer: epochs={args.epochs}, batch={args.batch}, '
          f'max_len={args.max_len}, fp16={use_fp16}, '
          f'steps/epoch≈{max(1, len(texts)//args.batch)}')

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds if not args.smoke else None,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=_accuracy,
    )

    print('training ...')
    if args.resume_from:
        if not Path(args.resume_from).exists():
            sys.exit(f'resume checkpoint 不存在: {args.resume_from}')
        print(f'  resuming from <- {args.resume_from}')
    start = time.time()
    result = trainer.train(resume_from_checkpoint=args.resume_from)
    elapsed = time.time() - start
    print(f'  train done in {elapsed:.0f}s '
          f'({elapsed/max(1, result.metrics.get("train_global_step", 1)):.2f}s/step)')
    print(f'  train metrics: {json.dumps(result.metrics, ensure_ascii=False)}')

    if not args.smoke:
        eval_metrics = trainer.evaluate()
        print(f'  eval(valid 1 万) metrics: '
              f'{json.dumps(eval_metrics, ensure_ascii=False)}')

    _save_best(trainer, tokenizer, out_dir)

    # 汇总指标存一份 json(供 README/对比引用)
    summary = {**(result.metrics if args.smoke else eval_metrics),
               'train_samples': len(texts), 'n_per_class': n_per_class}
    (out_dir / 'metrics.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nV3 微调完成。产物: {out_dir}  (含 metrics.json)')


if __name__ == '__main__':
    main()
