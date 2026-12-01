# OrbitAll Docker artifact

This is the recommended way to install and run OrbitAll. The image bakes in
everything the old `setup_env.sh` had to install at runtime: a pinned CUDA 12.6
PyTorch, the PyG companion wheels, `tblite` from PyPI as a manylinux wheel,
and the vendored g-xTB binary from `third_party/g-xtb/`.

The host needs only:
- Docker
- NVIDIA driver + NVIDIA Container Toolkit (for `--gpus all`)

## What's inside

- `python:3.11-slim-bookworm` base
- `uv` as the package manager (single static binary, fast resolver)
- PyTorch 2.7.1 + cu126 (CUDA runtime bundled in the wheel)
- torch-geometric + scatter/sparse/cluster for `torch-2.7.1+cu126`
- `tblite` >=0.4,<1 from PyPI (manylinux wheel, ships `libtblite.so` + Python bindings; Hessian QM9 features in the paper were generated with tblite 0.3.0)
- g-xTB binary at `/opt/g-xtb/xtb-6.7.1/bin/xtb` (also on `$PATH`)
- OrbitAll + vendored `torch_gauge` (`third_party/torch_gauge`) + bundled fairchem, all `uv pip install -e`
- `GXTB_BIN_DIR` set so `GxTBInterface()` works with no kwargs

## Build

```bash
docker build -t orbitall:latest .
```

Build args you can override (defaults are tested):

| ARG             | Default | Notes                                     |
|-----------------|---------|-------------------------------------------|
| `TORCH_VERSION` | 2.7.1   | Must have matching PyG wheels             |
| `TORCH_CUDA`    | cu126   | Must match host driver capability         |
| `UV_VERSION`    | 0.5.11  | The uv release downloaded into the image  |

## Run

```bash
docker run --gpus all -it --rm \
    -v "$PWD/data:/workspace/data" \
    -v "$PWD/checkpoints:/workspace/checkpoints" \
    orbitall:latest
```

Inside the container the repo lives at `/workspace/OrbitAll` (installed in
editable mode), `xtb` is on `PATH`, and `import tblite.interface` works.

The smoke suite ran during `docker build` without GPU access. To verify
the `--gpus all` runtime and the full model registry separately:

```bash
docker run --gpus all --rm orbitall:latest pytest -q tests/
```

Expected: `33 passed, 1 skipped`. If
`tests/smoke/test_environment.py::test_gpu_attached` skips, `--gpus all`
wasn't attached or the NVIDIA Container Toolkit isn't set up.

To run the data-generation example end-to-end:

```bash
docker run --gpus all --rm \
    -v "$PWD/examples/01_create_orbital_features:/work" \
    -w /work \
    orbitall:latest \
    python add_xtb_features.py --hdf5 qm9star_example.hdf5
```

## Ship as a portable tarball

```bash
# Compress the image to a portable tarball.
docker save orbitall:latest | zstd -19 -T0 -o orbitall.tar.zst

# Send orbitall.tar.zst via your file share of choice.
# Receiving side:
zstd -d < orbitall.tar.zst | docker load
docker run --gpus all -it --rm orbitall:latest
```

To build from source instead of loading the tarball, clone the repo and run
`docker build`.

## Troubleshooting

- **`docker build` fails on `uv pip install torch`**: your network is
  blocking `download.pytorch.org`. Build on a different network or proxy.
- **`torch.cuda.is_available()` is False at runtime**: missing `--gpus all`,
  or host driver predates CUDA 12.6.
- **`tblite` import works but g-xtb subprocess fails**:
  `docker run ... orbitall:latest xtb --version` should print 6.7.1.
- **SCF convergence errors from `tblite`**: not an install issue. Pass a
  looser `cutoff` or different `spin_pol` to `GFN1xTBInterface`, or check
  that the input geometry is sane.
- **Image too big to ship**: `docker save | zstd -19` is already aggressive.
  If smaller is required, switch to a multi-stage build that strips uv,
  apt caches, and the gcc-built scientific wheels' debug symbols.
