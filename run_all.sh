#!/usr/bin/env bash
# usage: bash run_all.sh <folder with extracted BedPress shards>
set -e
BED="$1"; [ -d "$BED" ] || { echo "give the BedPress folder"; exit 1; }
mkdir -p cache figures
python body.py; python contact.py; python sim.py "$BED"; python model.py 5
python experiments.py main ablation ood shared extra sweeps examples
python bedpress.py "$BED"; python stats.py; python timing.py
python figs_schematic.py figures; python figs_results.py figures
