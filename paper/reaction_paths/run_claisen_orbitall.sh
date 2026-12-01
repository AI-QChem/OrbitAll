#!/bin/bash
# Claisen rearrangement of allyl p-tolyl ether with OrbitAll-T1xSolv (Fig. 2, Supplementary Figs 6-7).
# Protocol used in the paper: 8 intermediate images, FIRE; pre-relaxation to Fmax < 0.2 eV/Å,
# then climbing-image NEB to Fmax < 0.05 eV/Å; endpoints optimized with FIRE to Fmax < 0.02 eV/Å.
# Usage: bash run_claisen_orbitall.sh [solvent ...]   (default: all solvents of the paper)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CKPT="$(realpath "${CKPT:-$HERE/checkpoints/orbitall_t1xsolv_delta}")"   # unzipped Zenodo checkpoint
S="$HERE/structures/claisen"
SOLVENTS=("${@:-vacuum water methanol toluene acetonitrile acetone benzene isopropanol}")
for SOLVENT in ${SOLVENTS[@]}; do
  OUT="runs/claisen_orbitall/$SOLVENT"; mkdir -p "$OUT"; pushd "$OUT" >/dev/null
  python "$HERE/orbitall_neb.py" --reactant "$S/reactant_final.xyz" --product "$S/product_final.xyz" \
      --output-dir neb --n-images 8 --optimizer fire --relax-fmax 0.2 --relax-steps 1000 \
      --ci-fmax 0.05 --ci-steps 2000 --solvent "$SOLVENT" --pretrained-path "$CKPT" --savefig
  for END in reactant product; do
    python "$HERE/orbitall_ase_opt.py" --structure "$S/${END}_to_opt.xyz" --output-dir "opt_$END" \
        --output-name "$END.xyz" --solvent "$SOLVENT" --pretrained-path "$CKPT" --optimizer fire --steps 500 --fmax 0.02 --device cuda
  done
  python "$HERE/record_ts.py" --traj neb/neb_ci.traj --n-images 8 --output ts.xyz
  popd >/dev/null
done
