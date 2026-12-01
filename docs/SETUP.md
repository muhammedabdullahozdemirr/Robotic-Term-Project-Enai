# Setup on macOS (Apple silicon)

Tested on 2026-11-11: Apple M4, 16 GB RAM, macOS 27.2, Xcode CLT (Apple clang 21), uv 0.9.5.

## Steps for a new team member

```bash
git clone --recurse-submodules https://github.com/muhammedabdullahozdemirr/Robotic-Term-Project-Enai.git enai-mapf
cd enai-mapf
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -r third_party/MAPF-GPT/docker/requirements.txt --override env/overrides.txt
uv pip install cmake pytest
```

If the repo was cloned without `--recurse-submodules`:

```bash
git submodule update --init
```

The submodule is pinned to MAPF-GPT commit `d630744`. Do not run `git submodule update --remote`.
If `patches/` contains `.patch` files, apply them as described in `patches/README.md`.

Check:

```bash
python -c "import torch, pogema; print(torch.__version__, torch.backends.mps.is_available())"
```

Expected: `2.10.0 True`.

Run the example. Upstream scripts use relative paths, so run them from inside the upstream folder:

```bash
cd third_party/MAPF-GPT
python example.py --map_name validation-mazes-seed-000 --model 2M --num_agents 32 --device mps
```

Expected output ends with `ISR: 1.0, CSR: 1.0, SoC: 1189`. The animation is saved to
`third_party/MAPF-GPT/svg/validation-mazes-seed-000-2M-seed-0.svg` and weights to `third_party/MAPF-GPT/weights/`.
The first run takes about 30 s because it compiles the C++ observation generator and downloads the weights.

## Deviations from upstream

| item | upstream asks for | we use | why |
|---|---|---|---|
| MAPF-GPT | `main` | commit `d630744` (2026-04-23), as submodule | fixed version for the whole project |
| pogema-toolbox | branch `toolbox-for-pogema-2.0` (`2bbe777`, 2026-02-23) in `docker/requirements.txt`; unpinned `main` in `pyproject.toml` | `main` at `8556e1f` (2026-04-17) | the old branch breaks `example.py` (problem 1 below) |
| pogema | toolbox `main` pulls unpinned pogema `main` | `main` at `2ed519e` (2026-04-22) | last pogema commit before MAPF-GPT `d630744`; later commits (Sep 2026) change the `soft` collision system used in evaluation |
| cmake | not listed | `cmake` 4.4.4 from PyPI in the venv | needed only to build LaCAM |

The pins are in `env/overrides.txt` and applied with `uv pip install --override`. Upstream files are not changed.

## Problems and fixes

### 1. `AttributeError: 'MultiMapWrapper' object has no attribute 'enable_animation'`

`docker/requirements.txt` pins pogema-toolbox to the old branch `toolbox-for-pogema-2.0` (Feb 2026).
There `MultiMapWrapper` is a plain gymnasium `Wrapper` and does not forward `enable_animation` to POGEMA 2.0.
The current `example.py` was written for toolbox `main`, where it subclasses `PogemaWrapper`.

Fix: install with `--override env/overrides.txt`, which pins

| package | commit | date |
|---|---|---|
| pogema-toolbox | `8556e1f` (main) | 2026-04-17 |
| pogema | `2ed519e` (main) | 2026-04-22 |

Toolbox `main` depends on unpinned pogema `main`. We pin pogema to the last commit before the latest MAPF-GPT
commit (2026-04-23). Later pogema commits (Sep 2026) change the `soft` collision system used by the evaluation,
which could move results away from the paper.

### 2. OpenMP / libomp

The observation generator (`mapf_gpt/observation_generator.cpp`) is compiled by cppimport on first import.
On macOS it uses Homebrew libomp if `/opt/homebrew/opt/libomp` exists, otherwise it builds without OpenMP.
Both work. `brew install libomp` is optional.

The linker warning `building for macOS-15.1, but linking with dylib ... libomp.dylib which was built for newer version` is harmless.

The build writes `mapf_gpt/.rendered.observation_generator.cpp` and `mapf_gpt/observation_generator.cpython-310-darwin.so`.
cppimport rebuilds automatically when the `.cpp`/`.h` files change.

### 3. LaCAM (`dataset/lacam`)

Status: compiles on macOS, but the Python wrapper will not find it without changes. Not fixed yet.

- No prebuilt library is in the repo. `dataset/lacam/inference.py` runs `cmake . && make` inside the source folder on import if `liblacam.so` is missing.
- `cmake` is not installed by default. `uv pip install cmake` (4.4.4) puts it in the venv.
- An out-of-tree test build (`cmake -S dataset/lacam -B <build dir> && cmake --build <build dir>`) succeeds.
  The `libpthread.so` link entry becomes `-lpthread` and links fine.
- On macOS the output is `liblacam.dylib`, not `liblacam.so`. The wrapper checks for `liblacam.so`, so it would rebuild on every import,
  and `LacamInferenceConfig.lacam_lib_path` defaults to `lacam/liblacam.so`, which would fail to load.
- `ctypes.CDLL` loads the `.dylib` and the `run_lacam` symbol is exported.
- Our code does not import the upstream wrapper. `enai/lacam.py` loads the library from `lacam-build/` (ignored by git) with ctypes.
  Build it from the repo root:
  `cmake -S third_party/MAPF-GPT/dataset/lacam -B lacam-build -DCMAKE_BUILD_TYPE=Release && cmake --build lacam-build -j8`.
  `run_lacam` writes `lacam_log.txt` to the working directory, so `enai/lacam.py` switches to a temp folder first.
- Warning in `lacam3/src/post_processing.cpp:85` (multi-character char constant `'tmp_map'`) only affects a log line.

### 4. Other notes

- Weights for 2M/6M/85M are downloaded automatically from Hugging Face on first use (85M is about 1 GB).
- Do not download the training dataset (256 GB). We do not train.
- If a conda environment is active, run `conda deactivate` first or call `.venv/bin/python` directly.
