"""
model_eval - 模型评估

加载 models/text-clf-model.pkl，在模型从未见过的测试集上评估，
输出整体准确率与逐类别的 precision / recall / F1。

运行方式（项目根目录）：
    PYTHONIOENCODING=utf-8 python -m src.model_eval

Author: 骆昊
Version: 0.0.1
"""
from pathlib import Path

import joblib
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
    print(f'loading model <- {Config.model_file} ...')
    pipeline = joblib.load(Config.model_file)

    print('loading test set ...')
    texts, labels = _load(Config.test_pre_file)
    print(f'test samples: {len(texts)}')

    predictions = pipeline.predict(texts)
    accuracy = accuracy_score(labels, predictions)
    print(f'\n===== test accuracy: {accuracy:.4f} '
          f'({accuracy:.2%}) =====\n')

    names = _class_names(Config.class_file)
    if len(names) < 10:
        print(f'[warning] class file has only {len(names)} names; '
              'falling back to numeric labels.')
        target = None
    else:
        target = names[:10]
    print(classification_report(labels, predictions, target_names=target, digits=4))


if __name__ == '__main__':
    main()
