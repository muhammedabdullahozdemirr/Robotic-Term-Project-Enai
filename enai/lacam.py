import ctypes
import os
import tempfile
import time
from pathlib import Path

from enai.upstream import ROOT

LIB = ROOT / "lacam-build" / "liblacam.dylib"
_lib = None


def _load():
    global _lib
    if _lib is None:
        if not LIB.exists():
            raise FileNotFoundError(f"{LIB} missing; build with: cmake -S third_party/MAPF-GPT/dataset/lacam -B lacam-build "
                                    "-DCMAKE_BUILD_TYPE=Release && cmake --build lacam-build")
        _lib = ctypes.CDLL(str(LIB))
        _lib.run_lacam.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_float]
        _lib.run_lacam.restype = ctypes.c_char_p
        os.chdir(tempfile.mkdtemp(prefix="lacam-"))
    return _lib


def map_text(grid):
    rows = "\n".join("".join("@" if v else "." for v in row) for row in grid)
    return f"type octile\nheight {len(grid)}\nwidth {len(grid[0])}\nmap\n{rows}"


def scene_text(starts, goals, shape):
    lines = ["version 1"]
    for i, (s, g) in enumerate(zip(starts, goals)):
        lines.append(f"{i}\ttmp.map\t{shape[0]}\t{shape[1]}\t{s[1]}\t{s[0]}\t{g[1]}\t{g[0]}\t1")
    return "\n".join(lines) + "\n"


def solve(grid, starts, goals, time_limit=10.0):
    lib = _load()
    t = time.perf_counter()
    raw = lib.run_lacam(map_text(grid).encode(), scene_text(starts, goals, (len(grid), len(grid[0]))).encode(),
                        len(starts), time_limit).decode()
    wall = time.perf_counter() - t
    if raw.startswith("ERROR"):
        return dict(status=raw, wall_s=wall, paths=None, makespan=None)
    steps = [[tuple(int(v) for v in item.split(","))[::-1] for item in line.split("|") if item]
             for line in raw.strip().split("\n")]
    paths = [list(p) for p in zip(*steps)]
    return dict(status="OK", wall_s=wall, paths=paths, makespan=len(steps) - 1)
