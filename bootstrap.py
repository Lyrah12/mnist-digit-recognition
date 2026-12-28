"""Optional task-local dependencies; never changes the user's Python install."""
from pathlib import Path
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
local = Path(__file__).resolve().parent / ".deps"
if local.is_dir():
    sys.path.insert(0, str(local))
    if os.name == "nt" and (local / "torch" / "lib").is_dir():
        os.add_dll_directory(str(local / "torch" / "lib"))
