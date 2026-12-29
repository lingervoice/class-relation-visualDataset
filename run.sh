#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MS_RUN=${MS_RUN:-work/run}
p=${PYTHON:-python}
make mscrd/batch.so
action=${1:-test}
if [ "$#" -gt 0 ]; then shift; fi
run_module() { "$p" -m "mscrd.$1" "${@:2}"; }
case "$action" in
 test) "$p" -m unittest discover -s tests -v ;;
 scenes) run_module scenes ;;
 extract) run_module scenes;run_module encode "$@" ;;
 main) run_module scenes; run_module core "$@";run_module metrics "$@" ;;
 ranking) run_module ranking ;;
 check) run_module check ;;
 audit) run_module draws;run_module far audit;run_module far compare ;;
 grids) run_module grid F20_R18;run_module grid C10_R18;run_module runtime ;;
 e1) for module in baseline select e1 stats1 direction;do run_module "explanation.$module";done ;;
 e2) test -e "$MS_RUN/explanation/E2/lock.json" || run_module explanation.splits
 for module in e2 states stats2;do run_module "explanation.$module";done ;;
 figures) "$p" results/figures/plots.py "$@" ;;
 *) echo "Usage: bash run.sh test|scenes|extract|main|ranking|check|audit|grids|e1|e2|figures"; exit 2 ;;
esac
