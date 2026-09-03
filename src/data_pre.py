"""
data_pre - 数据清洗与预处理

对 data/raw/ 下的原始语料执行「清洗 → jieba 分词 → 去停用词」，
将预处理产物写入 data/pre/（每行：空格分词文本<TAB>类别编号，无表头，与 raw 行数一致）。

运行方式（项目根目录）：
    PYTHONIOENCODING=utf-8 python -m src.data_pre

Author: 骆昊
Version: 0.0.1
"""
import time
from pathlib import Path

import pandas as pd

from src.config import Config
from src.utils import preprocess_text


def preprocess_file(src: Path, dst: Path) -> dict:
    """读取原始语料，逐行清洗分词去停用词后写入预处理产物。"""
    df = pd.read_csv(src, sep='\t', names=['text', 'label'], encoding='utf-8')
    cleaned = df['text'].map(preprocess_text)
    empties = int((cleaned == '').sum())
    out = pd.DataFrame({'text': cleaned, 'label': df['label']})
    out.to_csv(dst, sep='\t', index=False, header=False,
               encoding='utf-8', lineterminator='\n')
    return {'rows': len(df), 'empties': empties}


def main() -> None:
    """处理 train / valid / test 三份原始语料。"""
    tasks = [
        (Config.train_raw_file, Config.train_pre_file, 'train'),
        (Config.valid_raw_file, Config.valid_pre_file, 'valid'),
        (Config.test_raw_file,  Config.test_pre_file,  'test'),
    ]
    print('preprocessing raw corpus with jieba ...')
    for src, dst, name in tasks:
        start = time.time()
        stat = preprocess_file(src, dst)
        elapsed = time.time() - start
        print(f'[{name:5s}] {stat["rows"]} rows, {stat["empties"]} empty '
              f'-> {dst}  ({elapsed:.1f}s)')


if __name__ == '__main__':
    main()
