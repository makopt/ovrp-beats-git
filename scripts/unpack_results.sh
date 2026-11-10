#!/usr/bin/env bash
# Unpack the run records of results/archives into results/runs/<group>/.
# Works from any directory. Archives larger than 95 MB are stored in parts (.part00, .part01, ...).
set -euo pipefail
cd "$(dirname "$0")/../results"
for g in ts_ml_study benchmark sensitivity new_instances hils_rvrp; do
  if [ -f "archives/$g.tar.xz" ]; then
    tar -xJf "archives/$g.tar.xz"
  elif ls "archives/$g.tar.xz.part"* >/dev/null 2>&1; then
    cat "archives/$g.tar.xz.part"* | tar -xJf -
  else
    echo "missing archive for $g" >&2; exit 1
  fi
  echo "unpacked results/runs/$g"
done
