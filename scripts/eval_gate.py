"""模型回归门禁。

读取评估报告里的 test accuracy，低于阈值返回非零退出码，
可接进训练流水线，防止新模型效果回退后直接上线。

用法:
    python scripts/eval_gate.py --report models/bert-v3/eval_report.txt
    python scripts/eval_gate.py --report models/bert-v3/eval_report.txt --min-accuracy 0.90
"""

import argparse
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_REPORT = ROOT_DIR / "models" / "bert-v3" / "eval_report.txt"

_ACC_PATTERNS = (
    re.compile(r"test accuracy:\s*([0-9.]+)"),
    re.compile(r"^\s*accuracy\s+([0-9.]+)", re.M),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="模型回归门禁")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="评估报告路径")
    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=0.915,
        help="准确率下限，默认 0.915（对应 91.5%% 门槛）",
    )
    return parser.parse_args()


def read_accuracy(path: Path) -> float:
    if not path.exists():
        raise FileNotFoundError(f"评估报告不存在: {path}")
    text = path.read_text(encoding="utf-8", errors="ignore")
    for pattern in _ACC_PATTERNS:
        match = pattern.search(text)
        if match:
            return float(match.group(1))
    raise ValueError(f"无法从 {path} 解析准确率")


def main() -> int:
    args = parse_args()
    try:
        accuracy = read_accuracy(args.report)
    except (FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2

    passed = accuracy >= args.min_accuracy
    status = "通过" if passed else "未通过"
    print(
        f"门禁{status}: 准确率 {accuracy:.4f} "
        f"{'>=' if passed else '<'} 门槛 {args.min_accuracy:.4f}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
