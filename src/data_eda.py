"""
data_eda - 探索性数据分析

对 data/raw/ 下的原始语料做快速探查：打印前几行、标签分布，
并复用 src.utils 的清洗/分词逻辑，直观展示「清洗前 → 清洗后」的差异。

运行方式（项目根目录）：
    PYTHONIOENCODING=utf-8 python -m src.data_eda

Author: 艾力
Version: 0.0.1
"""
import pandas as pd

from src.config import Config
from src.utils import clean_text, preprocess_text

# 替换符（U+FFFD）是采集丢字产生的典型脏字符，用它定位最值得观察的样本
_REPLACEMENT_CHAR = '�'


def _dirty_sample(df: pd.DataFrame) -> str:
    """返回一条含脏字符的文本作为清洗演示样本；若没有则退回第一行。"""
    mask = df['text'].str.contains(_REPLACEMENT_CHAR)
    if mask.any():
        return df.loc[mask, 'text'].iloc[0]
    return df['text'].iloc[0]


def main() -> None:
    df = pd.read_csv(Config.train_raw_file, sep='\t', names=['text', 'label'])
    print(f'train corpus: {len(df)} rows\n')

    print('===== first 5 rows (raw) =====')
    print(df.head().to_string(index=False), '\n')

    print('===== label distribution =====')
    print(df['label'].value_counts(normalize=True).sort_index().to_string(), '\n')

    print('===== clean vs raw: dirty sample =====')
    sample = _dirty_sample(df)
    print('raw :', repr(sample))
    print('clean:', clean_text(sample))
    print('pre :', preprocess_text(sample))

    print('\n===== clean vs raw: first 3 rows =====')
    for text in df['text'].head(3):
        print('raw :', text)
        print('pre :', preprocess_text(text))
        print()


if __name__ == '__main__':
    main()
