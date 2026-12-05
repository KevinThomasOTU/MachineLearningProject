"""M6 one-command regeneration of the MAIN TABLE and MAIN FIGURE (about 1 minute, CPU only).

    python m6_deliverables/code/m6_reproduce.py        (or: make m6   /   bash reproduce.sh)

What it does
  1. Rebuilds m5_main_table.csv/.md and m5_main_figure.png from the COMMITTED result files
     (validation predictions, cross-validation summary, one-shot test results, frozen configs).
     Bootstrap CIs are recomputed (2000 resamples, seed 42), so they are checked, not copied.
  2. Compares every headline number with m6_deliverables/expected_main_metrics.csv and prints PASS/FAIL.

What it does NOT do (on purpose)
  * It never fits a model and never reads the test split: the test split was scored exactly once in M5
    (lock file m5_deliverables/results/logs/TEST_USED.lock). Test numbers come from test_results.csv.
  * It does not append to the experiment log (M5_NO_LOG=1).
The full ~45 minute re-run from the raw data is `make m5-tune m5-analysis` (see README).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["M5_NO_LOG"] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "m5_deliverables" / "code"))

import pandas as pd  # noqa: E402

import m5_main_table  # noqa: E402
from m5_common import TABLES, FIGS  # noqa: E402

EXPECTED = ROOT / "m6_deliverables" / "expected_main_metrics.csv"
TOL = 0.0015   # absolute tolerance on Macro F1 (bootstrap is seeded, so normally identical)


def main() -> int:
    t0 = time.time()
    m5_main_table.main()
    got = pd.read_csv(TABLES / "m5_main_table.csv").set_index("Model")
    exp = pd.read_csv(EXPECTED).set_index("Model")
    ok = True
    print("\n=== Check against expected_main_metrics.csv (Macro F1) ===")
    print(f"{'Model':26s} {'val':>14s} {'test':>14s}   status")
    for m in exp.index:
        v = float(got.loc[m, "Val Macro F1"])
        t = float(str(got.loc[m, "Test Macro F1"]).split()[0])
        good = abs(v - exp.loc[m, "val_macro_f1"]) <= TOL and abs(t - exp.loc[m, "test_macro_f1"]) <= TOL
        ok &= good
        print(f"{m:26s} {v:7.3f}/{exp.loc[m, 'val_macro_f1']:.3f} {t:7.3f}/{exp.loc[m, 'test_macro_f1']:.3f}"
              f"   {'ok' if good else 'MISMATCH'}")
    print(f"\nTable : {TABLES / 'm5_main_table.md'}\nFigure: {FIGS / 'm5_main_figure.png'}")
    print(f"{'PASS' if ok else 'FAIL'} in {time.time() - t0:.0f}s (observed/expected shown above)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
