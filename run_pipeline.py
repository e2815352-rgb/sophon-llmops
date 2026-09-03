"""
run_pipeline - 离线训练流水线（Step1 数据预处理 → Step2 模型训练 → Step3 模型评估）

一键依次执行：
    src.data_pre     清洗 train / valid / test → data/pre/
    src.model_train  TF-IDF + 随机森林 → models/text-clf-model.pkl
    src.model_eval   在测试集上评估并打印分类报告

运行方式（项目根目录）：
    python run_pipeline.py

Author: 骆昊
Version: 0.0.1
"""
import sys
from pathlib import Path

# 将项目根目录加入 Python 搜索路径
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

# Windows 控制台默认 GBK，先把标准输出切到 UTF-8，避免中文乱码
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')

from src.data_pre import main as data_pre
from src.model_train import main as model_train
from src.model_eval import main as model_eval


def main() -> None:
    """离线训练流水线程序入口"""
    print('\n=== [Step 1/3] 数据清洗与准备 ===')
    data_pre()

    print('\n=== [Step 2/3] 训练并导出文本分类模型 ===')
    model_train()

    print('\n=== [Step 3/3] 模型评估 ===')
    model_eval()

    print('\n=== 离线训练流水线全部完成 ===')


if __name__ == '__main__':
    main()
