"""Run every test class at once, each in its own process: python3 -m tests"""

import os
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent


def classes(suite) -> set[str]:
    if isinstance(suite, unittest.TestSuite):
        return set().union(*map(classes, suite))
    if isinstance(suite, unittest.loader._FailedTest):   # a module that does not import must fail, not vanish
        return {suite.id().rpartition(".")[2]}
    return {f"{type(suite).__module__}.{type(suite).__name__}"}


def run(module: str) -> tuple[str, float, subprocess.CompletedProcess]:
    start = time.monotonic()
    done = subprocess.run([sys.executable, "-m", "unittest", module], cwd=HERE.parent, capture_output=True, text=True,
                          env=os.environ | {"OMP_NUM_THREADS": "1"})   # the processes already fill the machine
    return module, time.monotonic() - start, done


names = classes(unittest.defaultTestLoader.discover(str(HERE), top_level_dir=str(HERE.parent)))
failed = 0
with ThreadPoolExecutor(os.cpu_count()) as pool:
    for name, seconds, done in pool.map(run, sorted(names)):
        print(f"{'ok  ' if done.returncode == 0 else 'FAIL'} {name} {seconds:.1f}s  {done.stderr.strip().splitlines()[-1]}")
        if done.returncode:
            failed += 1
            print(done.stderr)
sys.exit(bool(failed))
