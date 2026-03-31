#!/usr/bin/env python3
"""Roofline analysis helpers for GEMM-like oneDNN cases."""

from __future__ import annotations

import re
from dataclasses import dataclass

SHAPE_RE = re.compile(r"^\s*(\d+)x(\d+)\s*:\s*(\d+)x(\d+)\s*$")

DTYPE_BYTES = {
    "f64": 8,
    "s64": 8,
    "u64": 8,
    "f32": 4,
    "s32": 4,
    "u32": 4,
    "bf16": 2,
    "f16": 2,
    "s16": 2,
    "u16": 2,
    "f8": 1,
    "s8": 1,
    "u8": 1,
}


@dataclass
class RooflineResult:
    m: int
    k: int
    n: int
    count: int
    total_ms: float
    avg_ms: float
    flops: float
    bytes_moved: float
    arithmetic_intensity: float
    peak_tflops: float
    peak_bandwidth_gbps: float
    ridge_point_ai: float
    ridge_point_tflops: float
    bandwidth_limited_tflops: float
    roofline_tflops: float
    achieved_tflops: float
    achieved_bandwidth_gbps: float
    bound_type: str
    roofline_efficiency_pct: float


def parse_problem_desc(problem_desc: str) -> tuple[int, int, int]:
    match = SHAPE_RE.match(problem_desc)
    if not match:
        raise ValueError(f"Unsupported problem_desc format: {problem_desc}")
    m, k_left, k_right, n = map(int, match.groups())
    if k_left != k_right:
        raise ValueError(f"Invalid problem_desc inner dims mismatch: {problem_desc}")
    return m, k_left, n


def _parse_dtype_map(memory_desc: str) -> dict[str, str]:
    dtype_map: dict[str, str] = {}
    for token in memory_desc.split():
        if ":" not in token:
            continue
        role, rest = token.split(":", 1)
        pieces = [piece for piece in rest.split(":") if piece]
        if not pieces:
            continue
        dtype_map[role] = pieces[0]
    return dtype_map


def _dtype_bytes(dtype: str) -> int:
    normalized = dtype.strip().lower()
    if normalized not in DTYPE_BYTES:
        raise ValueError(f"Unsupported dtype for roofline byte estimation: {dtype}")
    return DTYPE_BYTES[normalized]


def estimate_memory_bytes(m: int, k: int, n: int, memory_desc: str) -> float:
    dtype_map = _parse_dtype_map(memory_desc)

    src_dtype = dtype_map.get("src") or dtype_map.get("src_a")
    wei_dtype = dtype_map.get("wei") or dtype_map.get("src_b")
    dst_dtype = dtype_map.get("dst")

    if not src_dtype or not wei_dtype or not dst_dtype:
        raise ValueError(
            "memory_desc missing dtype info for src/src_a, wei/src_b, or dst"
        )

    src_bytes = _dtype_bytes(src_dtype)
    wei_bytes = _dtype_bytes(wei_dtype)
    dst_bytes = _dtype_bytes(dst_dtype)

    src_elems = m * k
    wei_elems = k * n
    dst_elems = m * n

    return float(src_elems * src_bytes + wei_elems * wei_bytes + dst_elems * dst_bytes)


def analyze_roofline(
    *,
    problem_desc: str,
    memory_desc: str,
    count: int,
    total_ms: float,
    avg_ms: float,
    peak_tflops: float,
    peak_bandwidth_gbps: float,
) -> RooflineResult:
    if avg_ms <= 0:
        raise ValueError("avg_ms must be positive for roofline analysis")
    if peak_tflops <= 0 or peak_bandwidth_gbps <= 0:
        raise ValueError("peak_tflops and peak_bandwidth_gbps must be positive")

    m, k, n = parse_problem_desc(problem_desc)

    flops = float(2 * m * k * n)
    bytes_moved = estimate_memory_bytes(m, k, n, memory_desc)
    arithmetic_intensity = flops / bytes_moved

    peak_flops_per_s = peak_tflops * 1e12
    peak_bw_bytes_per_s = peak_bandwidth_gbps * 1e9
    ridge_point_ai = peak_flops_per_s / peak_bw_bytes_per_s
    ridge_point_tflops = peak_tflops

    bandwidth_limited_flops_per_s = arithmetic_intensity * peak_bw_bytes_per_s
    bandwidth_limited_tflops = bandwidth_limited_flops_per_s / 1e12
    roofline_tflops = min(peak_tflops, bandwidth_limited_tflops)

    achieved_flops_per_s = flops / (avg_ms * 1e-3)
    achieved_tflops = achieved_flops_per_s / 1e12
    achieved_bandwidth_gbps = (bytes_moved / (avg_ms * 1e-3)) / 1e9

    bound_type = "compute-bound" if peak_tflops <= bandwidth_limited_tflops else "memory-bound"
    roofline_efficiency_pct = 0.0 if roofline_tflops <= 0 else (achieved_tflops / roofline_tflops) * 100.0

    return RooflineResult(
        m=m,
        k=k,
        n=n,
        count=count,
        total_ms=total_ms,
        avg_ms=avg_ms,
        flops=flops,
        bytes_moved=bytes_moved,
        arithmetic_intensity=arithmetic_intensity,
        peak_tflops=peak_tflops,
        peak_bandwidth_gbps=peak_bandwidth_gbps,
        ridge_point_ai=ridge_point_ai,
        ridge_point_tflops=ridge_point_tflops,
        bandwidth_limited_tflops=bandwidth_limited_tflops,
        roofline_tflops=roofline_tflops,
        achieved_tflops=achieved_tflops,
        achieved_bandwidth_gbps=achieved_bandwidth_gbps,
        bound_type=bound_type,
        roofline_efficiency_pct=roofline_efficiency_pct,
    )
