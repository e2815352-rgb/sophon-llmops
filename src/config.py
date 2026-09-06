"""
config - 训练模型相关配置类

Author: 骆昊
Version: 0.0.1
"""
from pathlib import Path
from dataclasses import dataclass

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    """配置类"""
    stopwords_file: Path = BASE_DIR / 'data' / 'stopwords.txt'
    class_file:     Path = BASE_DIR / 'data' / 'tmf_class.txt'

    train_raw_file: Path = BASE_DIR / 'data/raw' / 'tmf_train.txt'
    test_raw_file:  Path = BASE_DIR / 'data/raw' / 'tmf_test.txt'
    valid_raw_file: Path = BASE_DIR / 'data/raw/' / 'tmf_valid.txt'

    train_pre_file: Path = BASE_DIR / 'data/pre' / 'tmf_train.txt'
    test_pre_file:  Path = BASE_DIR / 'data/pre' / 'tmf_test.txt'
    valid_pre_file: Path = BASE_DIR / 'data/pre' / 'tmf_valid.txt'

    model_file:     Path = BASE_DIR / 'models' / 'text-clf-model.pkl'
    ftz_model_file: Path = BASE_DIR / 'models' / 'text-clf-model.ftz'

    # —— BERT (v3) 相关 ——
    bert_model_dir: Path = BASE_DIR / 'models' / 'bert-v3'   # 微调产物目录(from_pretrained 本地加载)
    bert_base: str = 'bert-base-chinese'                     # 预训练基座(hf-mirror 缓存)
    bert_hf_home: Path = BASE_DIR / 'models' / 'hf_cache'    # HF 本地缓存(HF_HOME)
