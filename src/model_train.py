"""
model_train - 训练文本分类模型（TF-IDF + 随机森林）

读取 data/pre 下已清洗分词的语料（train + valid 合并），
拟合 sklearn Pipeline(TfidfVectorizer → RandomForestClassifier)，
将整体持久化为 models/text-clf-model.pkl（推理时可一次 load 复用同一特征与分类逻辑）。

运行方式（项目根目录）：
    PYTHONIOENCODING=utf-8 python -m src.model_train

Author: 骆昊
Version: 0.0.1
"""
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from src.config import Config
from src.utils import split_tokens


def _load_texts(path: Path) -> tuple:
    """读取一份预处理语料，返回 (文本列表, 标签列表)。"""
    df = pd.read_csv(path, sep='\t', names=['text', 'label'])
    return df['text'].tolist(), df['label'].tolist()


def build_pipeline() -> Pipeline:
    """组装 TF-IDF + 随机森林管道。"""
    vectorizer = TfidfVectorizer(
        analyzer=split_tokens,      # 保留单字中文词与数字/英文 token
        min_df=5,                   # 出现次数 <5 的词视为噪声丢弃（控模型体积）
        sublinear_tf=True,          # 缓和长文本词频放大
        norm='l2',
    )
    classifier = RandomForestClassifier(
        n_estimators=200,
        max_features='sqrt',
        min_samples_leaf=3,         # 限制叶节点，抑制过深树、减小模型体积
        n_jobs=-1,                  # 使用全部 12 核
        random_state=42,
    )
    return Pipeline([('tfidf', vectorizer), ('clf', classifier)])


def main() -> None:
    # 本流程不做网格调参，故把验证集并入训练以增大样本；
    # 若日后引入 GridSearch，可改为仅用 train 训练、以 valid 调参。
    print('loading corpus ...')
    texts, labels = [], []
    for path, name in ((Config.train_pre_file, 'train'), (Config.valid_pre_file, 'valid')):
        t, y = _load_texts(path)
        print(f'  [{name}] {len(t)} samples')
        texts += t
        labels += y
    print(f'total training samples: {len(texts)}')

    pipeline = build_pipeline()
    print('training RandomForest (this may take a while) ...')
    start = time.time()
    pipeline.fit(texts, labels)
    elapsed = time.time() - start
    n_features = len(pipeline.named_steps['tfidf'].vocabulary_)
    print(f'fit done in {elapsed:.1f}s | vocab size: {n_features}')

    # 模型目录可能在 .gitignore 的 models/ 下，首次运行需创建
    Config.model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, Config.model_file, compress=3)
    size_mb = Config.model_file.stat().st_size / 1024 / 1024
    print(f'model saved -> {Config.model_file} ({size_mb:.1f} MB)')


if __name__ == '__main__':
    main()
