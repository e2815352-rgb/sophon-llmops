"""
config - 全局配置项

Author: 艾力
Version: 0.0.1
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class BaseConfig:
    """基础配置类（所有环境共享的公共配置）"""

    # 核心安全密匙（生产环境必须在 .env 中覆盖它）
    SECRET_KEY = os.getenv('SECRET_KEY', "fallback-secret-key-for-dev")

    # 数据库通用配置
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # 模型 v1:随机森林(joblib .pkl)
    MODEL_PATH_V1 = BASE_DIR / 'models' / 'text-clf-model.pkl'

    # 模型 v2:fastText 量化(.ftz)
    MODEL_PATH_V2 = BASE_DIR / 'models' / 'text-clf-model.ftz'

    # 模型 v3:BERT 微调产物目录(config.json + safetensors + tokenizer,自包含)
    MODEL_PATH_V3 = BASE_DIR / 'models' / 'bert-v3'

    # 兼容别名:默认指向 v2(fastText)
    MODEL_PATH = MODEL_PATH_V2

    # 类别清单文件路径（每行一个类别名，行号即类别编号）
    CLASS_FILE_PATH = BASE_DIR / 'data' / 'tmf_class.txt'


class DevelopmentConfig(BaseConfig):
    """开发环境配置"""

    DEBUG = True

    SQLALCHEMY_DATABASE_URI = os.getenv(
        'DATABASE_URL',
        f'sqlite:///{BASE_DIR / "app_dev.db"}'
    )


class ProductionConfig(BaseConfig):
    """生产环境配置"""

    DEBUG = False

    SQLALCHEMY_DATABASE_URI = os.getenv("DATABASE_URL")

    # 生产环境中间件配置
    SQLALCHEMY_ENGINE_OPTIONS = {
        'pool_size': 10,
        'pool_recycle': 3600,
        'max_overflow': 20
    }


# 不同环境对应的配置类
config_map = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'test': BaseConfig  # 可按需扩展单元测试配置
}
