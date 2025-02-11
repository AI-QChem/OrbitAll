# OrbSpin-baselines

## Environment Setup
Run setup_env.sh to install the necessary packages.
```bash
bash setup_env.sh
```

torch-gauge might throw an error, if it does, fix the following typo:
`torch-gauge/torch_gauge/o3/spherical.py` -> line 396 -> `if mode == "uest":` -> `elif mode == "uest":`
