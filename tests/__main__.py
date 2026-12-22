"""Run every test module at once, each in its own process: python3 -m tests"""

import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from os import cpu_count
from pathlib import Path

HERE = Path(__file__).parent


def run(module: str) -> tuple[str, float, subprocess.CompletedProcess]:
    start = time.monotonic()
    done = subprocess.run([sys.executable, "-m", "unittest", module], cwd=HERE.parent, capture_output=True, text=True)
    return module, time.monotonic() - start, done


failed = 0
with ThreadPoolExecutor(cpu_count()) as pool:
    for name, seconds, done in pool.map(run, sorted(f"tests.{p.stem}" for p in HERE.glob("test_*.py"))):
        print(f"{'ok  ' if done.returncode == 0 else 'FAIL'} {name} {seconds:.1f}s  {done.stderr.strip().splitlines()[-1]}")
        if done.returncode:
            failed += 1
            print(done.stderr)
sys.exit(bool(failed))
