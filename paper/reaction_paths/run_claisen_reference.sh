#!/bin/bash
# Reference NEB at wB97M-V/def2-TZVPD (+SMD) with GPU4PySCF (density fitting).
# Paper protocol: 8 intermediate images, FIRE; pre-relaxation to Fmax < 0.2 eV/Å, CI-NEB to Fmax < 0.05 eV/Å;
# endpoints optimized with BFGS to Fmax < 0.02 eV/Å (FIRE was used where BFGS did not converge: acetonitrile).
# Solvent names follow the SMD database (isopropanol = 2-propanol, THF = tetrahydrofuran).
# Usage: bash run_claisen_reference.sh [solvent ...]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
S="$HERE/structures/claisen"
SOLVENTS=("${@:-vacuum water methanol toluene acetonitrile acetone benzene 2-propanol tetrahydrofuran}")
for SOLVENT in ${SOLVENTS[@]}; do
  OUT="runs/claisen_reference/$SOLVENT"; mkdir -p "$OUT"; pushd "$OUT" >/dev/null
  python "$HERE/gpu4pyscf_neb.py" --reactant "$S/reactant_final.xyz" --product "$S/product_final.xyz" \
      --output-dir neb --n-images 8 --optimizer fire --relax-fmax 0.2 --relax-steps 200 \
      --ci-fmax 0.05 --ci-steps 1000 --smd-solvent "$SOLVENT" --savefig
  for END in reactant product; do
    python "$HERE/gpu4pyscf_ase_opt.py" --structure "$S/${END}_to_opt.xyz" --output-dir "opt_$END" \
        --output-name "$END.xyz" --smd-solvent "$SOLVENT" --fmax 0.02 --steps 200 --optimizer bfgs
  done
  python "$HERE/record_ts.py" --traj neb/neb_ci.traj --n-images 8 --output ts.xyz
  popd >/dev/null
done
