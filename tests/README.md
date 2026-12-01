# Test suite layout

The structure of `tests/` mirrors `src/orbitall/` one-to-one. A test for
`src/orbitall/<a>/<b>.py` lives at `tests/<a>/test_<b>.py`. The exception is
`tests/smoke/`, which is the install-validation suite that runs on every
Docker build.

```
tests/
├── conftest.py             # shared fixtures, marker handling
├── smoke/                  # fast (<30 s), no data, no GPU required
│   ├── test_environment.py     # torch + cuda runtime + tblite + xtb binary
│   ├── test_imports.py         # every public orbitall module imports
│   └── test_xtb_singlepoint.py # H2O GFN1-xTB through the full wrapper
├── interface/              # mirrors src/orbitall/interface/
├── models/                 # mirrors src/orbitall/models/
└── util/                   # mirrors src/orbitall/util/
                            # (data tests marked @integration)
```

## Running

```bash
# Smoke suite: fast, no external data.
pytest --smoke -q

# Unit tests (smoke + everything not marked integration).
pytest -q

# Full suite including integration tests (needs preprocessed data).
pytest --integration -q
```

Inside the Docker image the smoke suite runs automatically at the end of
`docker build`, so a build that succeeds is guaranteed to have a working
torch/CUDA/tblite/xtb stack.

## Markers

- `smoke`: must pass for the install to be considered usable; gates the
  Docker build.
- `integration`: exercises real data, GPU, or external state. Skipped by
  default; pass `--integration` to opt in.

Register new markers in `pyproject.toml > [tool.pytest.ini_options].markers`
rather than declaring them ad hoc, so `pytest --strict-markers` keeps
working.

## Adding a test

1. Find the source file: `src/orbitall/<a>/<b>.py`.
2. Create `tests/<a>/test_<b>.py` (creating intermediate `__init__.py` files
   if the directory is new).
3. Add `pytestmark = pytest.mark.smoke` only if it's fast and runs on every
   build; otherwise leave unmarked (unit) or add `@pytest.mark.integration`.
