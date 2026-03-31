#!/usr/bin/env python3
"""oneDNN verbose CLI analyzer.

Usage modes:
1) python analyzer.py --input xxx.txt
   -> total time by primitive
2) python analyzer.py --input xxx.txt --primitive xx
   -> total time by problem_desc under primitive
3) python analyzer.py --input xxx.txt --primitive xx --problem-desc xxx
   -> total time by memory_descriptors under primitive + problem_desc

The script aggregates only `exec` records and treats exec_time as milliseconds.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import pickle
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from roofline_analysis import analyze_roofline

CACHE_VERSION = 1
SHAPE_RE = re.compile(r"^\s*(\d+)x(\d+)\s*:\s*(\d+)x(\d+)\s*$")


@dataclass
class PrimitiveRecord:
    event_kind: str
    primitive: str
    memory_descriptors: str
    problem_desc: str
    exec_time_ms: float

    @property
    def is_exec(self) -> bool:
        return self.event_kind == "exec"


class FriendlyArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        print(f"analyzer.py: error: {message}", file=sys.stderr)
        print(
            "hint: use `-h` to view full parameter help; `-r/--roofline` enables roofline analysis mode.",
            file=sys.stderr,
        )
        raise SystemExit(2)


def parse_primitive_record(line: str, line_no: int) -> PrimitiveRecord | None:
    del line_no
    if not line.startswith("onednn_verbose,"):
        return None

    parts = line.rstrip("\n").split(",")
    if len(parts) < 13:
        return None
    if parts[2] != "primitive" or parts[3] == "info":
        return None

    event_kind = parts[3]
    primitive = parts[5]
    memory_descriptors = parts[8]
    problem_desc = ",".join(parts[11:-1]).strip()
    exec_time_raw = parts[-1].strip()

    if SHAPE_RE.match(problem_desc) is None and not problem_desc:
        return None

    try:
        exec_time_ms = float(exec_time_raw)
    except ValueError:
        return None

    return PrimitiveRecord(
        event_kind=event_kind,
        primitive=primitive,
        memory_descriptors=memory_descriptors,
        problem_desc=problem_desc,
        exec_time_ms=exec_time_ms,
    )


def parse_args() -> argparse.Namespace:
    parser = FriendlyArgumentParser(description="Analyze oneDNN verbose logs by CLI flags")
    parser.add_argument("-i", "--input", required=True, help="Input log file path")
    parser.add_argument("-p", "--primitive", help="Primitive name, e.g. matmul")
    parser.add_argument("-pd", "--problem-desc", help="Problem desc, e.g. 4x4096:4096x24576")
    parser.add_argument(
        "-n",
        "--top-n",
        type=int,
        default=None,
        help="Max rows to print (default when omitted: 5).",
    )
    parser.add_argument(
        "--cache-dir",
        help="Optional cache directory. Default: <input_dir>/.cache/onednn_analyzer",
    )
    parser.add_argument(
        "--memory-desc",
        "-md",
        help="Memory descriptor string for filtering a specific case",
    )
    parser.add_argument(
        "-r",
        "--roofline",
        action="store_true",
        help="Run roofline analysis for a specific primitive + problem_desc + memory_desc case",
    )
    parser.add_argument(
        "-ptf",
        "--peak-tflops",
        type=float,
        help="Device peak compute throughput in TFLOPS (required for --roofline)",
    )
    parser.add_argument(
        "-pbw",
        "--peak-bandwidth-gbps",
        type=float,
        help="Device peak memory bandwidth in GB/s (required for --roofline)",
    )
    return parser.parse_args()


def format_float(value: float) -> str:
    if not math.isfinite(value):
        return "nan"
    return f"{value:.6f}"


def truncate(value: object, width: int) -> str:
    text = str(value)
    if len(text) <= width:
        return text
    if width <= 3:
        return text[:width]
    return text[: width - 3] + "..."


def print_table(title: str, rows: list[dict[str, object]], columns: list[str]) -> None:
    print(f"\n=== {title} ===")
    if not rows:
        print("(empty)")
        return

    widths = {col: len(col) for col in columns}
    for row in rows:
        for col in columns:
            widths[col] = max(widths[col], len(str(row.get(col, ""))))

    width_caps = {
        "primitive": 30,
        "problem_desc": 60,
        "memory_descriptors": 90,
    }
    for col, cap in width_caps.items():
        if col in widths:
            widths[col] = min(widths[col], cap)

    header = "  ".join(f"{col:<{widths[col]}}" for col in columns)
    divider = "  ".join("-" * widths[col] for col in columns)
    print(header)
    print(divider)
    for row in rows:
        print(
            "  ".join(
                f"{truncate(row.get(col, ''), widths[col]):<{widths[col]}}"
                for col in columns
            )
        )


def _bump(stats: dict[str, dict[str, float]], key: str, value: float) -> None:
    bucket = stats.setdefault(key, {"count": 0.0, "total_ms": 0.0})
    bucket["count"] += 1
    bucket["total_ms"] += value


def _bump_nested(
    stats: dict[str, dict[str, dict[str, float]]],
    key1: str,
    key2: str,
    value: float,
) -> None:
    level1 = stats.setdefault(key1, {})
    bucket = level1.setdefault(key2, {"count": 0.0, "total_ms": 0.0})
    bucket["count"] += 1
    bucket["total_ms"] += value


def _bump_nested3(
    stats: dict[str, dict[str, dict[str, dict[str, float]]]],
    key1: str,
    key2: str,
    key3: str,
    value: float,
) -> None:
    level1 = stats.setdefault(key1, {})
    level2 = level1.setdefault(key2, {})
    bucket = level2.setdefault(key3, {"count": 0.0, "total_ms": 0.0})
    bucket["count"] += 1
    bucket["total_ms"] += value


def aggregate_exec_rows(input_path: Path) -> tuple[
    dict[str, dict[str, float]],
    dict[str, dict[str, dict[str, float]]],
    dict[str, dict[str, dict[str, dict[str, float]]]],
    int,
]:
    by_primitive: dict[str, dict[str, float]] = {}
    by_primitive_problem: dict[str, dict[str, dict[str, float]]] = {}
    by_primitive_problem_mem: dict[str, dict[str, dict[str, dict[str, float]]]] = {}

    exec_records = 0
    with input_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.startswith("onednn_verbose,"):
                continue
            record = parse_primitive_record(line, line_no)
            if record is None or not record.is_exec:
                continue

            exec_records += 1
            primitive = record.primitive or "unknown"
            problem_desc = record.problem_desc or "unknown"
            mem_desc = record.memory_descriptors or "unknown"
            value = record.exec_time_ms

            _bump(by_primitive, primitive, value)
            _bump_nested(by_primitive_problem, primitive, problem_desc, value)
            _bump_nested3(by_primitive_problem_mem, primitive, problem_desc, mem_desc, value)

    return by_primitive, by_primitive_problem, by_primitive_problem_mem, exec_records


def get_input_signature(input_path: Path) -> dict[str, Any]:
    stat = input_path.stat()
    return {
        "path": str(input_path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def get_cache_path(input_path: Path, cache_dir: Path | None) -> Path:
    target_dir = cache_dir or (input_path.resolve().parent / ".cache" / "onednn_analyzer")
    target_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(str(input_path.resolve()).encode("utf-8")).hexdigest()[:16]
    return target_dir / f"{input_path.stem}.{key}.pkl"


def load_cached_aggregates(cache_path: Path, signature: dict[str, Any]) -> tuple[
    dict[str, dict[str, float]],
    dict[str, dict[str, dict[str, float]]],
    dict[str, dict[str, dict[str, dict[str, float]]]],
    int,
] | None:
    if not cache_path.exists():
        return None

    try:
        with cache_path.open("rb") as handle:
            payload = pickle.load(handle)
    except Exception:
        return None

    if payload.get("cache_version") != CACHE_VERSION:
        return None
    if payload.get("signature") != signature:
        return None

    data = payload.get("data")
    if not isinstance(data, tuple) or len(data) != 4:
        return None
    return data


def save_cached_aggregates(
    cache_path: Path,
    signature: dict[str, Any],
    data: tuple[
        dict[str, dict[str, float]],
        dict[str, dict[str, dict[str, float]]],
        dict[str, dict[str, dict[str, dict[str, float]]]],
        int,
    ],
) -> None:
    payload = {
        "cache_version": CACHE_VERSION,
        "signature": signature,
        "data": data,
    }
    with cache_path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_or_build_aggregates(
    input_path: Path,
    cache_dir: Path | None,
) -> tuple[
    dict[str, dict[str, float]],
    dict[str, dict[str, dict[str, float]]],
    dict[str, dict[str, dict[str, dict[str, float]]]],
    int,
    bool,
]:
    signature = get_input_signature(input_path)
    cache_path = get_cache_path(input_path, cache_dir)
    cached = load_cached_aggregates(cache_path, signature)
    if cached is not None:
        by_primitive, by_primitive_problem, by_primitive_problem_mem, exec_records = cached
        return by_primitive, by_primitive_problem, by_primitive_problem_mem, exec_records, True

    data = aggregate_exec_rows(input_path)
    try:
        save_cached_aggregates(cache_path, signature, data)
    except Exception:
        pass

    by_primitive, by_primitive_problem, by_primitive_problem_mem, exec_records = data
    return by_primitive, by_primitive_problem, by_primitive_problem_mem, exec_records, False


def rank_stats(stats: dict[str, dict[str, float]], key_name: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for key, item in stats.items():
        count = int(item["count"])
        total_ms = float(item["total_ms"])
        avg_ms = total_ms / count if count else 0.0
        rows.append(
            {
                key_name: key,
                "count": count,
                "total_ms": format_float(total_ms),
                "avg_ms": format_float(avg_ms),
            }
        )
    rows.sort(key=lambda row: (float(row["total_ms"]), int(row["count"])), reverse=True)
    return rows


def print_kv_report(title: str, items: list[tuple[str, object]]) -> None:
    print(f"\n=== {title} ===")
    width = max(len(key) for key, _ in items)
    for key, value in items:
        print(f"{key:<{width}} : {value}")


def print_notes(notes: list[str]) -> None:
    filtered = [note for note in notes if note]
    if not filtered:
        return
    print("\nnotes:")
    for note in filtered:
        print(f"- {note}")


def print_roofline_grouped_report(
    *,
    primitive: str,
    problem_desc: str,
    memory_desc: str,
    result: Any,
) -> None:
    print_kv_report(
        "Roofline | Problem",
        [
            ("primitive", primitive),
            ("problem_desc", problem_desc),
            ("memory_desc", memory_desc),
            ("M", result.m),
            ("K", result.k),
            ("N", result.n),
            ("count", result.count),
            ("total_ms", format_float(result.total_ms)),
            ("avg_ms", format_float(result.avg_ms)),
            ("flops", f"{result.flops:.0f}"),
            ("bytes_moved", f"{result.bytes_moved:.0f}"),
            ("arithmetic_intensity(FLOP/Byte)", format_float(result.arithmetic_intensity)),
        ],
    )
    print_kv_report(
        "Roofline | Hardware",
        [
            ("peak_tflops", format_float(result.peak_tflops)),
            ("peak_bandwidth_gbps", format_float(result.peak_bandwidth_gbps)),
            ("hardware_ridge_point_ai(FLOP/Byte)", format_float(result.ridge_point_ai)),
            ("hardware_ridge_point_tflops", format_float(result.ridge_point_tflops)),
        ],
    )
    print_kv_report(
        "Roofline | Conclusion",
        [
            ("bandwidth_limited_tflops", format_float(result.bandwidth_limited_tflops)),
            ("roofline_tflops", format_float(result.roofline_tflops)),
            ("achieved_tflops", format_float(result.achieved_tflops)),
            ("achieved_bandwidth_gbps", format_float(result.achieved_bandwidth_gbps)),
            ("bound_type", result.bound_type),
            ("roofline_efficiency_pct", format_float(result.roofline_efficiency_pct)),
        ],
    )


def build_roofline_problem_rows(
    *,
    primitive: str,
    by_primitive_problem_mem: dict[str, dict[str, dict[str, dict[str, float]]]],
    peak_tflops: float,
    peak_bandwidth_gbps: float,
) -> list[dict[str, object]]:
    problem_rows: list[dict[str, object]] = []
    problem_map = by_primitive_problem_mem[primitive]

    for problem_desc, mem_map in problem_map.items():
        total_count = 0
        total_ms = 0.0
        weighted_eff_sum = 0.0
        bound_ms: dict[str, float] = {}

        for mem_desc, case_stats in mem_map.items():
            count = int(case_stats["count"])
            case_total_ms = float(case_stats["total_ms"])
            avg_ms = case_total_ms / count if count else 0.0

            total_count += count
            total_ms += case_total_ms

            try:
                result = analyze_roofline(
                    problem_desc=problem_desc,
                    memory_desc=mem_desc,
                    count=count,
                    total_ms=case_total_ms,
                    avg_ms=avg_ms,
                    peak_tflops=peak_tflops,
                    peak_bandwidth_gbps=peak_bandwidth_gbps,
                )
                weighted_eff_sum += result.roofline_efficiency_pct * case_total_ms
                bound_ms[result.bound_type] = bound_ms.get(result.bound_type, 0.0) + case_total_ms
            except ValueError:
                bound_ms["unknown"] = bound_ms.get("unknown", 0.0) + case_total_ms

        avg_ms = total_ms / total_count if total_count else 0.0
        avg_efficiency_pct = (weighted_eff_sum / total_ms) if total_ms > 0 else 0.0
        dominant_bound_type = max(bound_ms.items(), key=lambda item: item[1])[0] if bound_ms else "unknown"

        problem_rows.append(
            {
                "problem_desc": problem_desc,
                "count": total_count,
                "total_ms": format_float(total_ms),
                "avg_ms": format_float(avg_ms),
                "md_cases": len(mem_map),
                "avg_eff_pct_wt_ms": format_float(avg_efficiency_pct),
                "dom_bound_by_ms": dominant_bound_type,
            }
        )

    problem_rows.sort(key=lambda row: (float(row["total_ms"]), int(row["count"])), reverse=True)
    return problem_rows


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Input file not found: {input_path}", file=sys.stderr)
        return 1

    if args.problem_desc and not args.primitive:
        print("`--problem-desc` requires `--primitive`.", file=sys.stderr)
        return 2

    if args.memory_desc and (not args.primitive or not args.problem_desc):
        print("`--memory-desc` requires both `--primitive` and `--problem-desc`.", file=sys.stderr)
        return 2

    if args.roofline:
        if not args.primitive:
            print(
                "`--roofline` requires `--primitive`.",
                file=sys.stderr,
            )
            return 2
        if args.peak_tflops is None or args.peak_bandwidth_gbps is None:
            print(
                "`--roofline` requires both `--peak-tflops` and `--peak-bandwidth-gbps`.",
                file=sys.stderr,
            )
            return 2

    top_n = args.top_n if args.top_n is not None else 5

    if top_n <= 0:
        print("`--top-n` must be > 0.", file=sys.stderr)
        return 2

    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    by_primitive, by_primitive_problem, by_primitive_problem_mem, exec_records, from_cache = load_or_build_aggregates(
        input_path,
        cache_dir,
    )

    if exec_records == 0:
        print("No oneDNN primitive exec records found.")
        return 0

    uses_top_n = (
        (not args.primitive)
        or (args.primitive and not args.problem_desc)
        or (args.roofline and args.primitive and args.problem_desc and not args.memory_desc)
    )
    top_n_note = "`--top-n` not provided, defaulting to top 5." if args.top_n is None and uses_top_n else ""

    print(f"exec_records={exec_records} (time unit: ms, cache={'hit' if from_cache else 'miss'})")

    if not args.primitive:
        rows = rank_stats(by_primitive, "primitive")[:top_n]
        print_table("Total time by primitive", rows, ["primitive", "count", "total_ms", "avg_ms"])
        print_notes([top_n_note])
        return 0

    primitive = args.primitive
    if primitive not in by_primitive_problem:
        print(f"Primitive not found: {primitive}", file=sys.stderr)
        print("Available primitives:")
        for name in sorted(by_primitive_problem.keys()):
            print(f"- {name}")
        return 3

    if not args.problem_desc and not args.roofline:
        rows = rank_stats(by_primitive_problem[primitive], "problem_desc")[:top_n]
        print_table(
            f"Total time by problem_desc for primitive={primitive}",
            rows,
            ["problem_desc", "count", "total_ms", "avg_ms"],
        )
        print_notes([top_n_note])
        return 0

    if args.roofline and not args.problem_desc:
        rows = build_roofline_problem_rows(
            primitive=primitive,
            by_primitive_problem_mem=by_primitive_problem_mem,
            peak_tflops=args.peak_tflops,
            peak_bandwidth_gbps=args.peak_bandwidth_gbps,
        )[:top_n]
        print_table(
            f"Roofline by problem_desc for primitive={primitive}",
            rows,
            [
                "problem_desc",
                "count",
                "total_ms",
                "avg_ms",
                "md_cases",
                "avg_eff_pct_wt_ms",
                "dom_bound_by_ms",
            ],
        )
        print_notes(
            [
                top_n_note,
                "`avg_eff_pct_wt_ms` = weighted avg roofline_efficiency_pct by total_ms; "
                "`dom_bound_by_ms` = bound type with largest total_ms share.",
                "add `-pd <problem_desc>` to view per-memory_desc roofline rows.",
            ]
        )
        return 0

    problem_desc = args.problem_desc
    if problem_desc not in by_primitive_problem_mem[primitive]:
        print(f"Problem desc not found for primitive={primitive}: {problem_desc}", file=sys.stderr)
        print("Available problem_desc examples (top by total_ms):")
        preview = rank_stats(by_primitive_problem[primitive], "problem_desc")[:10]
        for row in preview:
            print(f"- {row['problem_desc']}")
        return 4

    if args.roofline:
        memory_desc = args.memory_desc
        all_mem_stats = by_primitive_problem_mem[primitive][problem_desc]

        if memory_desc:
            if memory_desc not in all_mem_stats:
                print(
                    f"Memory desc not found for primitive={primitive}, problem_desc={problem_desc}",
                    file=sys.stderr,
                )
                print("Available memory_desc examples (top by total_ms):")
                mem_preview = rank_stats(
                    all_mem_stats,
                    "memory_descriptors",
                )[:10]
                for row in mem_preview:
                    print(f"- {row['memory_descriptors']}")
                return 5

            case_stats = all_mem_stats[memory_desc]
            count = int(case_stats["count"])
            total_ms = float(case_stats["total_ms"])
            avg_ms = total_ms / count if count else 0.0

            try:
                result = analyze_roofline(
                    problem_desc=problem_desc,
                    memory_desc=memory_desc,
                    count=count,
                    total_ms=total_ms,
                    avg_ms=avg_ms,
                    peak_tflops=args.peak_tflops,
                    peak_bandwidth_gbps=args.peak_bandwidth_gbps,
                )
            except ValueError as exc:
                print(f"Roofline analysis failed: {exc}", file=sys.stderr)
                return 6

            print_roofline_grouped_report(
                primitive=primitive,
                problem_desc=problem_desc,
                memory_desc=memory_desc,
                result=result,
            )
            return 0

        all_rows: list[dict[str, object]] = []
        sorted_mem_items = sorted(
            all_mem_stats.items(),
            key=lambda item: float(item[1]["total_ms"]),
            reverse=True,
        )
        for mem_desc_key, case_stats in sorted_mem_items:
            count = int(case_stats["count"])
            total_ms = float(case_stats["total_ms"])
            avg_ms = total_ms / count if count else 0.0

            efficiency_text = "N/A"
            bound_text = "N/A"
            try:
                result = analyze_roofline(
                    problem_desc=problem_desc,
                    memory_desc=mem_desc_key,
                    count=count,
                    total_ms=total_ms,
                    avg_ms=avg_ms,
                    peak_tflops=args.peak_tflops,
                    peak_bandwidth_gbps=args.peak_bandwidth_gbps,
                )
                efficiency_text = format_float(result.roofline_efficiency_pct)
                bound_text = result.bound_type
            except ValueError:
                pass

            all_rows.append(
                {
                    "memory_descriptors": mem_desc_key,
                    "count": count,
                    "total_ms": format_float(total_ms),
                    "avg_ms": format_float(avg_ms),
                    "roofline_efficiency_pct": efficiency_text,
                    "bound_type": bound_text,
                }
            )

        print_table(
            (
                "Roofline by memory_descriptors "
                f"for primitive={primitive}, problem_desc={problem_desc}"
            ),
            all_rows,
            [
                "memory_descriptors",
                "count",
                "total_ms",
                "avg_ms",
                "roofline_efficiency_pct",
                "bound_type",
            ],
        )
        print_notes(
            [
                top_n_note,
                "add `-md <memory_desc>` for a more detailed single-case roofline report "
                "(Problem/Hardware/Conclusion sections).",
            ]
        )
        return 0

    rows = rank_stats(by_primitive_problem_mem[primitive][problem_desc], "memory_descriptors")[:top_n]
    print_table(
        f"Total time by memory_descriptors for primitive={primitive}, problem_desc={problem_desc}",
        rows,
        ["memory_descriptors", "count", "total_ms", "avg_ms"],
    )
    print_notes([top_n_note])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
