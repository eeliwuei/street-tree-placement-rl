#!/bin/bash
# Generate all rule designs, write the config list from the manifest, then start the SOLWEIG evaluation.
# Usage: gen_then_eval.sh [parallel_conditions] [processes_per_condition]   (defaults 10 and 10)
cd "$(dirname "$0")"
PY_GEN="${TREE_RL_PY_TORCH:-python3}"     # gen_rules_v2.py imports policy/train_policy.py (torch)
OMP_NUM_THREADS=16 "$PY_GEN" gen_rules_v2.py > gen_v2.log 2>&1 || { echo "gen failed" >> rules.status; exit 1; }
python3 -c "
import json
m=json.load(open('rules_v2_manifest.json'))['counts']
ks=sorted(m)
open('cfg_fwd.txt','w').write(''.join(k.replace('__',' ')+'\n' for k in ks))
print(len(ks))"
echo "gen_v2 done $(date -u)" >> rules.status
bash run_rules.sh cfg_fwd.txt "${1:-10}" "${2:-10}"
