"""bf16 GEMM microbenchmark for the s390x VXE weight_packed_linear kernel.

Times three paths on the Granite 4.2 3B projection shapes, M in {1, 8, 512}:

  bf16    F.linear on bf16 activations and weights (torch native)
  fp32    F.linear on fp32 activations and weights (OpenBLAS sgemm)
  packed  sgl_kernel.weight_packed_linear on a weight packed once

Each row is a Timer median with its IQR; a row whose IQR exceeds 5% of the
median is re-measured. GFLOP/s = 2*M*K*N / t. Compare only rows from one run:
other load on a shared machine moves the absolute numbers.

    python test/manual/kernels/bench_s390x_gemm.py --threads 1 16 32
"""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.benchmark import Timer

# (name, K, N) -- Granite 4.2 3B projections (K = in_features, N = out_features)
SHAPES = [
    ("gate_up", 2560, 16384),
    ("down", 8192, 2560),
    ("qkv", 2560, 3584),
    ("o_proj", 2560, 2560),
    ("lm_head", 2560, 100352),
]
MS = [1, 8, 512]
THREADS = [1, 8, 16, 32]
RERUNS = 2
IQR_LIMIT = 0.05  # re-measure when iqr / median exceeds this


def loadavg() -> str:
    try:
        with open("/proc/loadavg") as fh:
            return " ".join(fh.read().split()[:3])
    except OSError:
        return "?"


def make_inputs(K: int, N: int, M: int, dtype: torch.dtype):
    a = torch.randn(M, K, dtype=torch.float32).to(dtype)
    w = torch.randn(N, K, dtype=torch.float32).to(dtype)
    return a, w


def packed_linear_available():
    """True if torch.ops.sgl_kernel.weight_packed_linear can be called on this build."""
    try:
        import sgl_kernel  # noqa: F401  registers torch.ops.sgl_kernel
    except ImportError:
        return False
    try:
        if not hasattr(torch.ops, "sgl_kernel"):
            return False
        _ = torch.ops.sgl_kernel.weight_packed_linear  # attribute exists
        return True
    except Exception:
        return False


def bench_one(fn, label: str, threads: int, gflop: float):
    """Run Timer on fn at `threads` threads; re-measure if the IQR is too wide."""
    torch.set_num_threads(threads)
    runs = []
    for attempt in range(RERUNS + 1):
        t = Timer(stmt="fn()", globals={"fn": fn}, label=label, num_threads=threads)
        m = t.blocked_autorange(min_run_time=0.25)
        med = statistics.median(m.times)
        if len(m.times) > 1:
            q = statistics.quantiles(m.times, n=4)
            iqr = q[2] - q[0]
        else:
            iqr = 0.0
        runs.append((med, iqr, len(m.times)))
        if med > 0 and iqr / med <= IQR_LIMIT:
            break
    med, iqr, n = min(runs, key=lambda r: r[1] / r[0] if r[0] else 1e9)
    return med, iqr, n, len(runs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dtypes",
        nargs="+",
        default=["bf16", "fp32", "packed"],
        choices=["bf16", "fp32", "packed"],
    )
    ap.add_argument("--threads", nargs="+", type=int, default=THREADS)
    ap.add_argument("--m", nargs="+", type=int, default=MS, dest="ms")
    ap.add_argument("--out", default=None, help="append the table to this file")
    args = ap.parse_args()

    torch.set_num_interop_threads(1)
    has_packed = packed_linear_available()
    dtypes = [d for d in args.dtypes if d != "packed" or has_packed]

    hdr = [
        f"# bench_s390x_gemm.py  {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        f"# host={platform.machine()} torch={torch.__version__} cpus={os.cpu_count()} "
        f"loadavg={loadavg()}",
        f"# dtypes={dtypes} packed_linear={'yes' if has_packed else 'no'} "
        f"threads={args.threads} M={args.ms}",
        "# columns: shape K N M threads dtype median_ms iqr_ms iqr_pct gflops runs",
    ]
    for line in hdr:
        print(line)

    rows = []
    for name, K, N in SHAPES:
        for M in args.ms:
            if M > 256 and name == "lm_head":
                continue  # 263 GFLOP per call; too slow on the native bf16 path
            gflop = 2.0 * M * K * N / 1e9
            for dtype in dtypes:
                torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
                if dtype == "packed":
                    torch_dtype = torch.bfloat16
                a, w = make_inputs(K, N, M, torch_dtype)
                if dtype in ("fp32", "bf16"):
                    # bind now: a late-bound closure over a/w breaks once they are rebound
                    fn = lambda a=a, w=w: F.linear(a, w)  # noqa: E731
                else:
                    # opaque packed tensor from the extension itself
                    try:
                        packed = torch.ops.sgl_kernel.convert_weight_packed(w)
                        fn = lambda a=a, packed=packed: (
                            torch.ops.sgl_kernel.weight_packed_linear(
                                a, packed, None, True
                            )
                        )  # noqa: E731
                        fn()  # probe once
                    except Exception as exc:  # noqa: BLE001
                        print(
                            f"# packed unavailable for {name} M={M}: {type(exc).__name__}: {exc}"
                        )
                        continue
                for th in args.threads:
                    med, iqr, n, runs = bench_one(fn, f"{name}/{dtype}", th, gflop)
                    gflops = gflop / med if med else float("nan")  # GFLOP / seconds
                    pct = 100.0 * iqr / med if med else float("nan")
                    row = (
                        name,
                        K,
                        N,
                        M,
                        th,
                        dtype,
                        med * 1e3,
                        iqr * 1e3,
                        pct,
                        gflops,
                        runs,
                    )
                    rows.append(row)
                    print(
                        "%-8s %5d %6d %4d %3d %-6s %9.3f %8.3f %6.1f %8.2f %d" % row,
                        flush=True,
                    )
    if args.out:
        with open(args.out, "a") as fh:
            for line in hdr:
                fh.write(line + "\n")
            for row in rows:
                fh.write("%-8s %5d %6d %4d %3d %-6s %9.3f %8.3f %6.1f %8.2f %d\n" % row)
            fh.write("\n")
        print(f"# appended {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
