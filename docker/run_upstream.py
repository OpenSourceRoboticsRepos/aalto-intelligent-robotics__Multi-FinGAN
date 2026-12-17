"""Run an upstream entry point (train.py or test.py) after loading docker/mfg_compat.py.

Usage: python docker/run_upstream.py train.py [train.py flags...]
       python docker/run_upstream.py test.py [test.py flags...]
"""
import os
import runpy
import sys

import mfg_compat

if __name__ == "__main__":
    script = os.path.join(mfg_compat.REPO, sys.argv[1])
    sys.argv = [script] + sys.argv[2:]
    os.chdir(mfg_compat.REPO)
    runpy.run_path(script, run_name="__main__")
