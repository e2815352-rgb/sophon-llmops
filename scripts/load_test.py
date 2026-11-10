"""HTTP 压测脚本。

固定并发、固定时长的封闭式压测，打 /api/v2/classify，输出 QPS、
P50/P95/P99 与错误率。线程池实现，只依赖 requests。

用法:
    python scripts/load_test.py --url http://127.0.0.1/api/v2/classify \
        --concurrency 32 --duration 60
    python scripts/load_test.py --url http://127.0.0.1:5000/api/v2/classify \
        --concurrency 8 --duration 20 --output reports/local.md
"""

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import requests

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sophon 分类服务压测")
    parser.add_argument(
        "--url", default="http://127.0.0.1/api/v2/classify", help="压测地址"
    )
    parser.add_argument("--concurrency", type=int, default=32, help="并发数")
    parser.add_argument("--duration", type=float, default=60.0, help="压测秒数")
    parser.add_argument("--warmup", type=float, default=10.0, help="预热秒数，不计入统计")
    parser.add_argument(
        "--text", default="上海新房今日开盘八折", help="请求文本"
    )
    parser.add_argument("--timeout", type=float, default=10.0, help="单请求超时")
    parser.add_argument("--output", type=Path, default=None, help="报告输出路径")
    parser.add_argument("--label", default="", help="报告标题备注，例如 单副本/三副本")
    return parser.parse_args()


def _worker(
    url: str,
    payload: dict,
    deadline: float,
    timeout: float,
    latencies: list[float],
    errors: list[str],
) -> None:
    session = requests.Session()
    while time.perf_counter() < deadline:
        started = time.perf_counter()
        try:
            response = session.post(url, json=payload, timeout=timeout)
            elapsed = time.perf_counter() - started
            if response.status_code == 200:
                latencies.append(elapsed)
            else:
                errors.append(f"HTTP {response.status_code}")
        except Exception as exc:  # noqa: BLE001
            errors.append(type(exc).__name__)


def _run_phase(
    url: str,
    payload: dict,
    concurrency: int,
    seconds: float,
    timeout: float,
) -> tuple[list[float], list[str]]:
    latencies: list[float] = []
    errors: list[str] = []
    deadline = time.perf_counter() + seconds
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(_worker, url, payload, deadline, timeout, latencies, errors)
            for _ in range(concurrency)
        ]
        for future in futures:
            future.result()
    return latencies, errors


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(p / 100 * (len(ordered) - 1))))
    return ordered[index]


def build_report(
    args: argparse.Namespace,
    latencies: list[float],
    errors: list[str],
    elapsed: float,
) -> dict:
    total = len(latencies) + len(errors)
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "label": args.label,
        "url": args.url,
        "concurrency": args.concurrency,
        "duration_s": round(elapsed, 1),
        "total_requests": total,
        "success": len(latencies),
        "errors": len(errors),
        "error_rate": round(len(errors) / total, 4) if total else 0.0,
        "qps": round(total / elapsed, 1) if elapsed else 0.0,
        "p50_ms": round(percentile(latencies, 50) * 1000, 1),
        "p95_ms": round(percentile(latencies, 95) * 1000, 1),
        "p99_ms": round(percentile(latencies, 99) * 1000, 1),
        "mean_ms": round(statistics.fmean(latencies) * 1000, 1) if latencies else 0.0,
        "error_samples": errors[:5],
    }


def write_report(report: dict, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"报告已写入 {output}")


def print_summary(report: dict) -> None:
    print()
    print(f"目标: {report['url']}  并发 {report['concurrency']}  时长 {report['duration_s']}s")
    print(f"总请求 {report['total_requests']}  成功 {report['success']}  错误 {report['errors']}")
    print(
        f"QPS {report['qps']}  P50 {report['p50_ms']}ms  "
        f"P95 {report['p95_ms']}ms  P99 {report['p99_ms']}ms  "
        f"平均 {report['mean_ms']}ms  错误率 {report['error_rate']:.2%}"
    )


def main() -> int:
    args = parse_args()
    payload = {"text": args.text}

    if args.warmup > 0:
        print(f"预热 {args.warmup}s ...")
        _run_phase(args.url, payload, args.concurrency, args.warmup, args.timeout)

    print(f"开始压测 {args.duration}s ...")
    started = time.perf_counter()
    latencies, errors = _run_phase(
        args.url, payload, args.concurrency, args.duration, args.timeout
    )
    elapsed = time.perf_counter() - started

    report = build_report(args, latencies, errors, elapsed)
    print_summary(report)

    output = args.output or (
        REPORT_DIR / f"loadtest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    write_report(report, output)
    return 0 if report["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
