#!/bin/bash
# Full pipeline: every dataset is an independent benchmark, run one after the other; within a dataset the stages run
# sequentially. Usage:
#   setsid nohup ./run_all.sh > logs/run_all.log 2>&1 < /dev/null &
#   setsid nohup ./run_all.sh cotton > logs/run_all.log 2>&1 < /dev/null &    # only some datasets
#   tail -f logs/run_all.log        # progress; per-stage logs in logs/<dataset>/stage_<name>.log
# Re-running resumes: finished trainings, cached predictions and frozen artifacts are reused.
cd "$(dirname "$0")"
DATASETS=("$@")
[ $# -eq 0 ] && DATASETS=(insect12c cotton wheat)
mkdir -p logs

echo "[$(date '+%F %T')] setup"
uv sync || exit 1
(cd envs/dfine && uv sync) || exit 1

for ds in "${DATASETS[@]}"; do
  mkdir -p "logs/$ds"
  for stage in audit tests rq1 rq2 rq3 rq4 report; do
    echo "[$(date '+%F %T')] $ds | stage $stage: start"
    if [ "$stage" = tests ]; then
      AGROPEST_DATASET="$ds" uv run python tests/test_pipeline.py > "logs/$ds/tests.log" 2>&1
    else
      uv run python reproduce.py --dataset "$ds" --stage "$stage" > "logs/$ds/stage_${stage}.log" 2>&1
    fi
    rc=$?
    echo "[$(date '+%F %T')] $ds | stage $stage: exit code $rc"
    if [ $rc -ne 0 ]; then
      echo "stopping: $ds stage $stage failed (see logs/$ds/). Re-run this script to resume;"
      echo "finished trainings and cached predictions are reused."
      exit $rc
    fi
  done
done
echo "[$(date '+%F %T')] overview (all datasets): start"
uv run python reproduce.py --stage overview > logs/stage_overview.log 2>&1
echo "[$(date '+%F %T')] overview: exit code $?"
echo "[$(date '+%F %T')] ALL DONE"
