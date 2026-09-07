"""
run_pipeline - BERT v3 离线训练流水线(Step1 校验原始语料 → Step2 BERT 微调 → Step3 BERT 评估)

一键依次执行:
    src.model_train_bert  微调 bert-base-chinese → models/bert-v3/(含 tokenizer、metrics.json)
    src.model_eval_bert   在 data/raw/tmf_test.txt(1 万条,模型未见)上评估并打印分类报告

注意:
    * 与 fastText 旧流水线不同,BERT 直接吃 data/raw 原文、不需要 jieba 分词产物
      (data/pre),故不再调用 src.data_pre,只做三份原始语料的存在性校验。
    * 在 chengdu_q3_tmf 环境运行(CUDA torch 2.13+cu126 下自动走 GPU / fp16;无 CUDA 时自动回落 CPU);首次会自动经 hf-mirror 拉基座。
    * 冒烟(--smoke)会把模型导出到默认 models/bert-v3、覆盖正式模型!
      建议冒烟时加 --out 指向临时目录,如:
          python run_pipeline.py --smoke --out models/bert-smoke
    * 旧的 fastText 训练/评估仍保留,可单独运行:
          python -m src.model_train && python -m src.model_eval

运行方式(项目根目录):
    python run_pipeline.py                      # 默认: 每类 2000 → 共 2 万, 3 epoch
    python run_pipeline.py --smoke              # 冒烟: 每类 20、仅 2 步, 验证链路
    python run_pipeline.py --n-per-class 18000  # 全量 18 万
    # 其余训练参数与 src.model_train_bert 一一对应(见下方 argparse)

Author: 艾力
Version: 0.2.0
"""
import argparse
import sys
from pathlib import Path

# 将项目根目录加入 Python 搜索路径
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

# Windows 控制台默认 GBK,先把标准输出切到 UTF-8,避免中文乱码
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')

from src.config import Config
# import 时会顺带执行 model_train_bert 顶层的 HF_HOME / hf-mirror 设置,须在 transformers 首次 import 前
from src.model_train_bert import main as bert_train
from src.model_eval_bert import main as bert_eval

# 与 src.model_train_bert 参数保持同名同默认,便于一键复现 v3
_TRAIN_FLAGS = ('--n-per-class', '--max-len', '--batch', '--epochs',
                '--lr', '--seed', '--out', '--resume-from')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='run_pipeline.py',
        description='BERT v3 离线训练流水线(校验 raw → 微调 → 测试集评估)')
    parser.add_argument('--n-per-class', type=int, default=2000,
                        help='每类采样条数(默认 2000 → 共 2 万)')
    parser.add_argument('--max-len', type=int, default=64)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=str, default=str(Config.bert_model_dir),
                        help='微调产物目录(默认 models/bert-v3;冒烟请改到临时目录以免覆盖正式模型)')
    parser.add_argument('--smoke', action='store_true',
                        help='冒烟:每类 20 条、2 步,快速验证链路')
    parser.add_argument('--resume-from', type=str, default=None,
                        help='从指定 Trainer checkpoint 续训(需与训练参数一致)')
    parser.add_argument('--eval-model', type=str, default=None,
                        help='评估所用模型目录(默认跟随 --out 的训练产物)')
    return parser


def _invoke(entry, argv: list) -> None:
    """以给定 argv 调用子模块的 main()(其内部用 argparse 读 sys.argv)。"""
    old_argv = sys.argv[:]
    sys.argv = ['run_pipeline.py', *argv]
    try:
        entry()
    finally:
        sys.argv = old_argv


def _check_raw_files() -> None:
    """BERT 训练/评估读 data/raw 原文,启动前确认三份语料齐备。"""
    files = {
        'train': Config.train_raw_file,
        'valid': Config.valid_raw_file,
        'test': Config.test_raw_file,
    }
    missing = [name for name, p in files.items() if not p.exists()]
    if missing:
        sys.exit(f'[Step 1/3] 缺少原始语料 data/raw: {missing},请先放好再跑流水线')
    for name, p in files.items():
        print(f'  raw/{name:5s} ok -> {p}')


def main() -> None:
    args = build_parser().parse_args()
    out_dir = args.out

    print('\n=== [Step 1/3] 校验 data/raw 原始语料(BERT 直接读原文,无需 jieba 分词) ===')
    _check_raw_files()

    train_argv = []
    for flag in _TRAIN_FLAGS:
        value = getattr(args, flag.lstrip('-').replace('-', '_'))
        if value is None:
            continue
        train_argv += [flag, str(value)]
    if args.smoke:
        train_argv.append('--smoke')

    print(f'\n=== [Step 2/3] 微调 bert-base-chinese -> {out_dir} ===')
    _invoke(bert_train, train_argv)

    print('\n=== [Step 3/3] 在测试集上评估 BERT ===')
    eval_model = args.eval_model or out_dir
    _invoke(bert_eval, ['--model', eval_model])

    print('\n=== BERT v3 离线训练流水线全部完成 ===')


if __name__ == '__main__':
    main()
