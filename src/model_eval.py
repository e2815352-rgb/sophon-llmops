"""
model_eval - 模型评估

加载 models/text-clf-model.bin（fastText），在模型从未见过的测试集上评估，
输出整体准确率与逐类别的 precision / recall / F1。

运行方式（项目根目录）：
    PYTHONIOENCODING=utf-8 python -m src.model_eval

Author: 艾力
Version: 0.0.1
"""
from pathlib import Path

import fasttext
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

from src.config import Config


def _class_names(path: Path) -> list:
    """读取类别清单（每行一个英文名，行号即类别编号）。"""
    names = [line.strip() for line in path.open(encoding='utf-8') if line.strip()]
    return names


def _load(path: Path) -> tuple:
    df = pd.read_csv(path, sep='\t', names=['text', 'label'])
    return df['text'].tolist(), df['label'].tolist()


def main() -> None:
    print(f'loading model <- {Config.ftz_model_file} ...')
    model = fasttext.load_model(str(Config.ftz_model_file))

    print('loading test set ...')
    texts, labels = _load(Config.test_pre_file)
    print(f'test samples: {len(texts)}')

    labels_pred_raw, _ = model.predict(texts, k=1)
    y_pred = [int(item[0].replace('__label__', '')) for item in labels_pred_raw]
    y_true = [int(label) for label in labels]

    accuracy = accuracy_score(y_true, y_pred)
    print(f'\n===== test accuracy: {accuracy:.4f} '
          f'({accuracy:.2%}) =====\n')

    names = _class_names(Config.class_file)
    if len(names) < 10:
        print(f'[warning] class file has only {len(names)} names; '
              'falling back to numeric labels.')
        target = None
    else:
        target = names[:10]
    print(classification_report(y_true, y_pred, target_names=target, digits=4))


if __name__ == '__main__':
    main()
