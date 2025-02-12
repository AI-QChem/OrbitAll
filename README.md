# OrbSpin-baselines

## Environment Setup
Run setup_env.sh to install the necessary packages.
```bash
bash setup_env.sh
```

If torch-gauge throws an error, fix the following typo:
`torch-gauge/torch_gauge/o3/spherical.py` -> line 396 -> `if mode == "uest":` -> `elif mode == "uest":`

## Testing
Run the following command to test the environment setup:
```bash
pytest tests
```