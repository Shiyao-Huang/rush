"""Rush Live: a GPT-Live-style full-duplex realtime voice service for the Rush family (MLX)."""
import os as _os

# Single-threaded CPU BLAS, set before numpy/scipy load. The only CPU matmul is the log-mel filterbank (~30 MFLOP,
# a few ms on one core). OpenBLAS's threaded path deadlocked here on 2026-11-30: one thread spun in exec_blas for
# minutes while its worker threads slept, which froze the perception loop and then the whole event loop.
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_k, "1")

__version__ = "0.1.0"
