#!/bin/bash
# Reference NEB for the cyclopentadiene + methyl vinyl ketone Diels-Alder reaction at wB97M-V/def2-TZVPD (+SMD)
# with GPU4PySCF (Supplementary Fig. 8). 10 intermediate images, FIRE; pre-relaxation to Fmax < 0.2 eV/Å,
# CI-NEB to Fmax < 0.05 eV/Å; reactants (CP, MVK) and product optimized separately with BFGS (Fmax < 0.02 eV/Å).
# Usage: bash run_diels_alder_reference.sh [solvent ...]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
S="$HERE/structures/diels_alder"
SOLVENTS=("${@:-vacuum water methanol toluene}")
for SOLVENT in ${SOLVENTS[@]}; do
  OUT="runs/diels_alder_reference/$SOLVENT"; mkdir -p "$OUT"; pushd "$OUT" >/dev/null
  python "$HERE/gpu4pyscf_neb.py" --reactant "$S/reactant_final.xyz" --product "$S/product_final.xyz" \
      --output-dir neb --n-images 10 --optimizer fire --relax-fmax 0.2 --relax-steps 200 \
      --ci-fmax 0.05 --ci-steps 1000 --smd-solvent "$SOLVENT" --savefig
  for END in cp mvk; do
    python "$HERE/gpu4pyscf_ase_opt.py" --structure "$S/$END.xyz" --output-dir "opt_$END" \
        --output-name "$END.xyz" --smd-solvent "$SOLVENT" --fmax 0.02 --steps 200 --optimizer bfgs
  done
  python "$HERE/gpu4pyscf_ase_opt.py" --structure "$S/product_final.xyz" --output-dir opt_product \
      --output-name product.xyz --smd-solvent "$SOLVENT" --fmax 0.02 --steps 200 --optimizer bfgs
  python "$HERE/record_ts.py" --traj neb/neb_ci.traj --n-images 10 --output ts.xyz
  popd >/dev/null
done
