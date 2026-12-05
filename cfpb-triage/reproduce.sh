#!/usr/bin/env bash
# Regenerates the main table and figure from committed result files (about 1 min, CPU only).
# Run from the cfpb-triage/ directory after: pip install -r requirements.txt && pip install -e .
set -euo pipefail
python m6_deliverables/code/m6_reproduce.py
