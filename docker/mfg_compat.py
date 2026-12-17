"""Compatibility shim for running Multi-FinGAN (written for torch 1.5 + mayavi) in this image.

Import it before any Multi-FinGAN module: it puts the repository on sys.path, registers
docker/mpl_plots.py as ``utils.plots`` (mayavi no longer builds here), and caps the number of
joblib workers: test.py computes hand/object intersection volumes with
``Parallel(n_jobs=24)``; every loky worker imports torch, and 24 of them need more than 20 GB
of RAM. The cap is MFG_JOBS (default 6).
"""
import os
import sys

REPO = os.environ.get("MFG_ROOT", "/mfg")
HERE = os.path.dirname(os.path.abspath(__file__))
for path in (REPO, HERE):
    if path not in sys.path:
        sys.path.insert(0, path)

import joblib  # noqa: E402
import mpl_plots  # noqa: E402
import utils  # noqa: E402

MAX_JOBS = int(os.environ.get("MFG_JOBS", "6"))
_Parallel = joblib.Parallel


class CappedParallel(_Parallel):
    """joblib.Parallel with n_jobs limited to MFG_JOBS."""

    def __init__(self, n_jobs=None, *args, **kwargs):
        if n_jobs is None or n_jobs < 0 or n_jobs > MAX_JOBS:
            n_jobs = MAX_JOBS
        super().__init__(n_jobs, *args, **kwargs)


joblib.Parallel = CappedParallel

sys.modules["utils.plots"] = mpl_plots
utils.plots = mpl_plots
