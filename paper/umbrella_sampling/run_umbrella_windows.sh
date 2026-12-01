#!/bin/bash
# UMA-s-1p2 explicit-solvent umbrella sampling of the Claisen rearrangement (Fig. 2G, Supplementary Figs 9-10).
# 31 windows per solvent: xi = r_CC(forming) - r_CO(breaking) from -1.5 to +1.5 Å in 0.1 Å steps, k = 10 eV/Å^2,
# NVT 300 K, 0.5 fs, 5 ps equilibration + 10 ps production. Windows with |center| <= 0.6 Å start from the solvated TS,
# center > 0.6 Å from the solvated reactant, center < -0.6 Å from the solvated product.
# Initial PACKMOL boxes (25 Å cube): umbrella_sampling_uma.zip/<solvent>/initial_configurations/ in the Zenodo record.
# Requires fairchem (UMA) and PLUMED (py-plumed). Usage: bash run_umbrella_windows.sh <solvent> <initial_config_dir>
set -euo pipefail
SOLVENT=$1; INIT=$2
for C in $(seq -1.5 0.1 1.5); do
  C=$(printf "%.1f" "$C"); A=$(echo "$C" | tr -d '-')
  if (( $(echo "$A <= 0.6" | bc -l) )); then XYZ="$INIT/ts_solvated.extxyz"
  elif (( $(echo "$C > 0" | bc -l) )); then XYZ="$INIT/reactant_solvated.extxyz"
  else XYZ="$INIT/product_solvated.extxyz"; fi
  python uma_umbrella.py window --xyz "$XYZ" --out "$SOLVENT/window_${C}_k10.0" \
      --forming 1 9 --breaking 6 7 --center "$C" --k 10.0 --charge 0 --spin 1 --device cuda \
      --eq-steps 10000 --prod-steps 20000 --timestep-fs 0.5
done
# PMF (production data only: discard the first 500 COLVAR rows = 5 ps equilibration):
python uma_umbrella.py wham --cv-files "$SOLVENT/window_*/COLVAR" --out "$SOLVENT/wham" --discard 500
