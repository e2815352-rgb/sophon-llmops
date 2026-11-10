"""模型版本归档与切换。

把训练产物复制到 models/versions/<版本>/，并在 model_registry.json
里记录指标与创建时间，把 current 指向新版本。门禁未通过时不要调用。

用法:
    python scripts/promote_model.py --version v3-20261110 --model models/bert-v3
    python scripts/promote_model.py --version v2-20261110 --model models --dry-run
"""

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_REGISTRY = ROOT_DIR / "model_registry.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="模型版本归档")
    parser.add_argument("--version", required=True, help="版本号，例如 v3-20261110")
    parser.add_argument("--model", type=Path, required=True, help="源模型目录或文件")
    parser.add_argument(
        "--versions-dir",
        type=Path,
        default=ROOT_DIR / "models" / "versions",
        help="历史版本目录",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY,
        help="版本登记文件",
    )
    parser.add_argument("--accuracy", type=float, default=None, help="本次评估准确率")
    parser.add_argument("--macro-f1", type=float, default=None, help="本次 macro F1")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不复制")
    return parser.parse_args()


def load_registry(path: Path) -> dict:
    if not path.exists():
        return {"current": "", "versions": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"current": "", "versions": {}}


def main() -> int:
    args = parse_args()
    source = args.model
    if not source.exists():
        print(f"源模型不存在: {source}", file=sys.stderr)
        return 2

    target = args.versions_dir / args.version
    if args.dry_run:
        print(f"[dry-run] 将把 {source} 归档到 {target}，并更新 {args.registry}")
        return 0

    if target.exists():
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        target.mkdir(parents=True)
        shutil.copy2(source, target / source.name)

    registry = load_registry(args.registry)
    try:
        display_path = target.resolve().relative_to(ROOT_DIR).as_posix()
    except ValueError:
        display_path = str(target)
    registry.setdefault("versions", {})[args.version] = {
        "path": display_path,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "accuracy": args.accuracy,
        "macro_f1": args.macro_f1,
    }
    registry["current"] = args.version
    args.registry.write_text(
        json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"已归档到 {target}")
    print(f"registry 当前版本: {registry['current']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
