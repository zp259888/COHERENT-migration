"""Activate an explicit overlay AFTER Isaac's python.sh configures sys.path."""
import os
from pathlib import Path
import runpy
import site
import sys

deps = Path(os.environ["OG_DEPS_DIR"])
if not deps.is_dir():
    raise RuntimeError("Dependency overlay does not exist: " + str(deps))
if len(sys.argv) < 2:
    raise RuntimeError("Pass the container path of a Python script")
entry = Path(sys.argv[1]).resolve()
if not entry.is_file():
    raise FileNotFoundError(str(entry))

site.addsitedir(str(deps))
paths = [
    str(entry.parent),
    "/repo/OmniGibson", "/repo/OmniGibson/Benchmark", str(deps),
]
# Merely setting PYTHONPATH before python.sh is insufficient if the simulator
# prepends its bundled dependencies. This wrapper explicitly sets precedence.
sys.path[:] = paths + [p for p in sys.path if p not in paths]
os.environ["PYTHONPATH"] = os.pathsep.join(
    paths + [os.environ.get("PYTHONPATH", "")]
)
sys.argv = [str(entry)] + sys.argv[2:]
runpy.run_path(str(entry), run_name="__main__")
