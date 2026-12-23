"""Parallel processing over random samples of datasets. Import before numpy, so that every process uses one thread."""
import os
import time
from multiprocessing import get_context

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"


def run(function, tasks):
    """Results of function(task) for all tasks, in order. The environment variable WORKERS sets the number of processes."""
    t = time.time()
    with get_context("fork").Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        out = pool.map(function, tasks, chunksize=1)
    print(f"{function.__name__}: {len(out)} results in {time.time() - t:.0f} s", flush=True)
    return out
