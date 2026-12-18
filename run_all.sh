#!/usr/bin/env bash
# Rebuild the gold data, run the offline checks, then the three LLM evaluations.
#
#   ./run_all.sh            one run of each evaluation
#   RUNS=3 ./run_all.sh     three runs each (tables then show mean ± SD)
#
# Needs ANTHROPIC_API_KEY in the environment or in .env.
set -euo pipefail
cd "$(dirname "$0")"
if [ -f .env ]; then set -a; . ./.env; set +a; fi
: "${ANTHROPIC_API_KEY:?Set ANTHROPIC_API_KEY in .env or the environment}"
RUNS="${RUNS:-1}"
PY="${PYTHON:-python}"
mkdir -p results

echo "== Building gold data from data/efcamdat_60.csv"
"$PY" build_gold.py --csv data/efcamdat_60.csv --out data

echo "== Offline checks (no API calls)"
"$PY" eval1.py --selftest
"$PY" eval2.py --selftest
"$PY" eval3.py --selftest
"$PY" tests/test_offline.py

echo "== 3.1 Error detection"
"$PY" eval1.py --gold data/eval1.jsonl --out results/eval1 --runs "$RUNS" 2>&1 | tee results/eval1.log

echo "== 3.2 Revision gate"
"$PY" eval2.py --gold data/eval2.jsonl --out results/eval2 --runs "$RUNS" 2>&1 | tee results/eval2.log

echo "== 3.3 Simulated learners"
"$PY" eval3.py --gold data/eval1.jsonl --out results/eval3 --runs "$RUNS" 2>&1 | tee results/eval3.log

echo "== Done. Send back the folder results/ (CSV, JSONL, .tex and .log files)."
