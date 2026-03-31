# oneDNN Verbose Analyzer

A command-line tool for analyzing `onednn_verbose` text logs. It supports:

- Time summary by `primitive`
- Time summary by `primitive + problem_desc`
- Time summary by `primitive + problem_desc + memory_desc`
- Roofline analysis (single-case detailed report / multi-case summaries)
- Local cache for faster repeated runs when the input file is unchanged

## Project Structure

- `analyzer.py`: main entrypoint
- `roofline_analysis.py`: roofline computation logic
- `.cache/onednn_analyzer/*.pkl`: auto-generated cache files

## Requirements

- Python 3.9+
- No third-party dependencies (standard library only)

## Quick Start

### 1) Summary by primitive

```bash
python3 analyzer.py -i server_onednn_mm_profile.txt
```

### 2) Summary by problem_desc under a primitive

```bash
python3 analyzer.py -i server_onednn_mm_profile.txt -p matmul
```

### 3) Summary by memory_desc under primitive + problem_desc

```bash
python3 analyzer.py -i server_onednn_mm_profile.txt -p matmul -pd '4x4096:4096x24576'
```

### Example output (basic summary)

```text
exec_records=784584 (time unit: ms, cache=hit)
note: `--top-n` not provided, defaulting to top 5.

=== Total time by problem_desc for primitive=matmul ===
problem_desc        count   total_ms      avg_ms
------------------  ------  ------------  --------
4x4096:4096x24576   130624  71523.361928  0.547551
4x12288:12288x4096  130624  35702.450495  0.273322
...

notes:
- `--top-n` not provided, defaulting to top 5.
```

## Roofline Analysis

### A. Single-case detailed roofline report (recommended for deep dive)

```bash
python3 analyzer.py \
  -i server_onednn_mm_profile.txt \
  -p matmul \
  -pd '4x4096:4096x24576' \
  -md 'src:bf16::blocked:ab::f0 wei:bf16::blocked:ba::f0 dst:bf16::blocked:ab::f0' \
  -r -ptf 100 -pbw 400
```

Output sections:

- `Roofline | Problem`
- `Roofline | Hardware`
- `Roofline | Conclusion`

### B. Without `-md`: all memory_desc cases under one problem_desc

```bash
python3 analyzer.py -i server_onednn_mm_profile.txt -p matmul -pd '4x4096:4096x24576' -r -ptf 100 -pbw 400
```

Output columns:

- `memory_descriptors`
- `count`
- `total_ms`
- `avg_ms`
- `roofline_efficiency_pct`
- `bound_type`

### C. Without `-pd`: roofline overview by problem_desc under one primitive

```bash
python3 analyzer.py -i server_onednn_mm_profile.txt -p matmul -r -ptf 100 -pbw 400
```

Short columns used by default:

- `avg_eff_pct_wt_ms`: weighted average `roofline_efficiency_pct` by `total_ms`
- `dom_bound_by_ms`: bound type with the largest `total_ms` share

### Example output (roofline overview without `-pd`)

```text
exec_records=784584 (time unit: ms, cache=hit)

=== Roofline by problem_desc for primitive=matmul ===
problem_desc        count   total_ms      avg_ms    md_cases  avg_eff_pct_wt_ms  dom_bound_by_ms
------------------  ------  ------------  --------  --------  -----------------  ---------------
4x4096:4096x24576   130624  71523.361928  0.547551  1         92.026039          memory-bound
4x12288:12288x4096  130624  35702.450495  0.273322  1         92.193696          memory-bound
...

notes:
- `--top-n` not provided, defaulting to top 5.
- `avg_eff_pct_wt_ms` = weighted avg roofline_efficiency_pct by total_ms; `dom_bound_by_ms` = bound type with largest total_ms share.
- add `-pd <problem_desc>` to view per-memory_desc roofline rows.
```

### Example output (single-case detailed roofline)

```text
exec_records=784584 (time unit: ms, cache=hit)

=== Roofline | Problem ===
primitive                       : matmul
problem_desc                    : 8192x4096:4096x24576
memory_desc                     : src:bf16::blocked:ab::f0 wei:bf16::blocked:ba::f0 dst:bf16::blocked:ab::f0
...

=== Roofline | Hardware ===
peak_tflops                        : 100.000000
peak_bandwidth_gbps                : 400.000000
hardware_ridge_point_ai(FLOP/Byte) : 250.000000
...

=== Roofline | Conclusion ===
roofline_tflops         : 100.000000
achieved_tflops         : 92.453778
achieved_bandwidth_gbps : 37.619539
bound_type              : compute-bound
roofline_efficiency_pct : 92.453778
```

## Parameters

### Core Parameters

- `-i`, `--input`: input log file (required)
- `-p`, `--primitive`: primitive name (for example `matmul`)
- `-pd`, `--problem-desc`: problem size (for example `4x4096:4096x24576`)
- `-md`, `--memory-desc`: memory descriptor
- `-n`, `--top-n`: number of rows to print

### Roofline Parameters

- `-r`, `--roofline`: enable roofline mode
- `-ptf`, `--peak-tflops`: peak compute throughput (TFLOPS)
- `-pbw`, `--peak-bandwidth-gbps`: peak memory bandwidth (GB/s)

### Cache Parameter

- `--cache-dir`: custom cache directory
- Default cache directory: `<input_dir>/.cache/onednn_analyzer`

## Default Behavior

- If `--top-n` is not provided, the default is `top 5`.
- A `notes` block is printed when relevant (for default `top-n` and interpretation hints).
- Time aggregation is **exec-only**: only `event_kind == exec` is included.
- `create:*` events are ignored in summaries and roofline calculations.
- `exec_time` is treated as milliseconds (`ms`).

## Limitations

- **Event coverage**: only oneDNN `primitive` `exec` records are aggregated; `create:*` and other non-exec events are excluded.
- **Log format assumptions**: parsing targets `onednn_verbose` primitive lines (v1-style CSV-like format); unusual or heavily customized formats may be skipped.
- **Roofline shape support**: roofline currently expects GEMM-like `problem_desc` in `MxK:KxN` format.
- **Memory model simplification**: bytes moved are estimated from tensor shapes and dtypes (`src/src_a`, `wei/src_b`, `dst`) as a single-pass traffic model.
- **No cache/hierarchy modeling**: L1/L2/LLC reuse, prefetch behavior, and kernel fusion effects are not modeled in roofline equations.
- **Hardware peaks are user-provided**: roofline depends on `-ptf` and `-pbw`; incorrect peak values directly affect bound type and efficiency.
- **Mixed logs**: non-`onednn_verbose` lines are ignored (safe for mixed server logs, but no cross-correlation with request-level timestamps).
- **Summary-level approximations**: in primitive-level roofline overview (without `-pd`), `avg_eff_pct_wt_ms` is a `total_ms`-weighted average and `dom_bound_by_ms` is chosen by largest `total_ms` share.

