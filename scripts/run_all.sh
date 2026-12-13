#!/usr/bin/env bash
# Reproduce every number, table and figure in the paper from raw data.
#   bash scripts/run_all.sh          # full run (~1.5-2 h on an 18-core Apple M5 Pro)
#   SKIP_DOWNLOAD=1 bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}

if [[ -z "${SKIP_DOWNLOAD:-}" ]]; then
  $PY scripts/download_data.py          # EPİAŞ needs .env credentials (see .env.example)
fi
$PY src/carbon.py
$PY src/workload.py
$PY src/params.py
$PY src/memory.py

$PY tests/test_models.py                 # hand-checked toy instances
$PY src/experiments.py e1 e2 e3 e4 e5 e6 e7 sens
$PY src/figures.py
$PY src/graphical_abstract.py
$PY src/tables.py > /dev/null            # paper/generated/*.tex (numbers + tables)
if command -v tectonic > /dev/null; then
  (cd paper && tectonic -X compile 20230808066_paper.tex)
else
  echo "tectonic not found: compile paper/20230808066_paper.tex with pdflatex+bibtex or Overleaf"
fi
echo "done: results/*.csv, figures/*.pdf, abstract_graphic/, paper/20230808066_paper.pdf"
