#!/bin/bash
# Cyclopentadiene + methyl vinyl ketone Diels-Alder with OrbitAll-T1xSolv (Supplementary Fig. 8).
# 10 intermediate images, FIRE; reactants (CP, MVK) optimized separately, E_R = E_CP + E_MVK.
# Usage: bash run_diels_alder_orbitall.sh [solvent ...]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CKPT="$(realpath "${CKPT:-$HERE/checkpoints/orbitall_t1xsolv_delta}")"   # unzipped Zenodo checkpoint
S="$HERE/structures/diels_alder"
SOLVENTS=("${@:-vacuum water methanol toluene}")
for SOLVENT in ${SOLVENTS[@]}; do
  OUT="runs/diels_alder_orbitall/$SOLVENT"; mkdir -p "$OUT"; pushd "$OUT" >/dev/null
  python "$HERE/orbitall_neb.py" --reactant "$S/reactant_final.xyz" --product "$S/product_final.xyz" \
      --output-dir neb --n-images 10 --optimizer fire --relax-fmax 0.2 --relax-steps 1000 \
      --ci-fmax 0.05 --ci-steps 2000 --solvent "$SOLVENT" --pretrained-path "$CKPT" --savefig
  for END in cp mvk; do
    python "$HERE/orbitall_ase_opt.py" --structure "$S/$END.xyz" --output-dir "opt_$END" \
        --output-name "$END.xyz" --solvent "$SOLVENT" --pretrained-path "$CKPT" --optimizer fire --steps 200 --fmax 0.02 --device cuda
  done
  python "$HERE/orbitall_ase_opt.py" --structure "$S/product_final.xyz" --output-dir opt_product \
      --output-name product.xyz --solvent "$SOLVENT" --pretrained-path "$CKPT" --optimizer fire --steps 200 --fmax 0.02 --device cuda
  python "$HERE/record_ts.py" --traj neb/neb_ci.traj --n-images 10 --output ts.xyz
  popd >/dev/null
done
