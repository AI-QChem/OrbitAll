#!/bin/bash
# UMA-s-1p2 (task 'omol') NEB for the cyclopentadiene + methyl vinyl ketone Diels-Alder reaction in vacuum
# (Supplementary Fig. 8). 10 intermediate images, FIRE; endpoints optimized with FIRE (Fmax < 0.02 eV/Å).
# Requires fairchem (UMA model access). Usage: bash run_diels_alder_uma.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
S="$HERE/structures/diels_alder"
OUT="runs/diels_alder_uma/vacuum"; mkdir -p "$OUT"; cd "$OUT"
python "$HERE/uma_neb.py" --reactant "$S/reactant_final.xyz" --product "$S/product_final.xyz" \
    --output-dir neb --n-images 10 --optimizer fire --relax-fmax 0.2 --relax-steps 1000 \
    --ci-fmax 0.05 --ci-steps 2000 --savefig
for END in cp mvk; do
  python "$HERE/uma_ase_opt.py" --structure "$S/$END.xyz" --output-dir "opt_$END" --output-name "$END.xyz" \
      --optimizer fire --steps 200 --fmax 0.02 --model uma-s-1p2 --device cuda --task-name omol
done
python "$HERE/uma_ase_opt.py" --structure "$S/product_final.xyz" --output-dir opt_product --output-name product.xyz \
    --optimizer fire --steps 200 --fmax 0.02 --model uma-s-1p2 --device cuda --task-name omol
python "$HERE/record_ts.py" --traj neb/neb_ci.traj --n-images 10 --output ts.xyz
