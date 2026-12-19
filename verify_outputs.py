"""Check that a run reproduces the deposited results.

    python verify_outputs.py --outdir output

1. Checks that Results.xlsx is the file that was analysed (SHA-256).
2. Compares every table in --outdir with the matching sheet of S1 Data
   (supporting/S1_Data.xlsx): same rows, same labels, and numbers equal
   within --tol (default 1e-6, absolute). The two fitted-model tables
   (Tables 3 and 4) are allowed a larger difference, explained at MODEL_TOL.
3. Compares the STROBE and TRIPOD+AI content of checklists.py with the
   matching S1 Data sheets.

Exit status 0 if everything matches, 1 otherwise. Written for the deposit.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS_SHA256 = "19a793d66d38bc23d5ea848ccad5a86f6f85a520651d53201c1dec116e429abf"

# output CSV -> sheet of S1 Data
SHEETS = {
    "S1_observation_flow.csv": "S1_observation_flow",
    "Table1_endorsement.csv": "S1_item_missingness",
    "Table2_role.csv": "Table2_role_strata",
    "S2_homogeneity_tests.csv": "S2_homogeneity_tests",
    "S3_stratum_proportions.csv": "S3_stratum_proportions",
    "Table3_contextual_performance.csv": "Table3_contextual_perf",
    "Table4_tepper_performance.csv": "Table4_tepper_perf",
    "S4_confusion_binary.csv": "S4_confusion_binary",
    "S4_confusion_ordinal.csv": "S4_confusion_ordinal",
    "Table5_escalation.csv": "Table5_escalation",
    "S5_profile_search.csv": "S5_profile_search",
    "S8_submitted_vs_observed.csv": "S8_submitted_vs_observed",
}


# Fitted-model tables: the logistic-regression and proportional-odds fits
# use L-BFGS on likelihoods that are nearly flat for some items (for some
# folds the Hessian is singular). The point where the optimiser stops then
# depends on the machine's floating-point arithmetic, so values can differ in
# the third decimal between machines. Everything else is exact.
MODEL_TOL = {
    "Table3_contextual_performance.csv": 1e-4,
    "Table4_tepper_performance.csv": 5e-3,
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def compare(a, b, tol):
    """Return (ok, note) for two tables that should be identical."""
    extra = [c for c in b.columns if c not in a.columns]
    if [c for c in a.columns if c not in b.columns]:
        return False, "column names differ"
    b = b[list(a.columns)]  # the workbook may add label columns
    if a.shape != b.shape:
        return False, f"shape {a.shape} vs {b.shape}"
    worst = 0.0
    for c in a.columns:
        x, y = a[c], b[c]
        xn = pd.to_numeric(x, errors="coerce")
        yn = pd.to_numeric(y, errors="coerce")
        if xn.notna().sum() == x.notna().sum() and x.notna().any():
            both_nan = xn.isna() & yn.isna()
            if (xn.isna() != yn.isna()).any():
                return False, f"missing values differ in {c}"
            d = (xn - yn).abs()[~both_nan]
            worst = max(worst, float(d.max()) if len(d) else 0.0)
        else:
            # the workbook writes an em dash where the CSV writes "-"
            xs = x.astype("string").str.strip().fillna("").replace("\u2014", "-")
            ys = y.astype("string").str.strip().fillna("").replace("\u2014", "-")
            if not (xs == ys).all():
                i = int(np.argmax((xs != ys).values))
                return False, f"text differs in {c}, row {i}: " \
                              f"{xs.iloc[i]!r} vs {ys.iloc[i]!r}"
    note = f"max abs difference {worst:.2e}"
    if extra:
        note += f" (workbook adds label column {', '.join(extra)})"
    return worst <= tol, note


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outdir", default="output")
    ap.add_argument("--input", default="Results.xlsx")
    ap.add_argument("--s1data", default="supporting/S1_Data.xlsx")
    ap.add_argument("--tol", type=float, default=1e-6)
    a = ap.parse_args()
    ok_all = True

    digest = sha256(a.input)
    ok = digest == RESULTS_SHA256
    ok_all &= ok
    print(f"[{'OK' if ok else 'FAIL'}] {a.input} SHA-256 {digest}")

    book = pd.read_excel(a.s1data, sheet_name=None)
    for csv, sheet in SHEETS.items():
        p = Path(a.outdir) / csv
        if not p.exists():
            print(f"[MISSING] {csv}")
            ok_all = False
            continue
        out, ref = pd.read_csv(p), book[sheet]
        ok, note = compare(out, ref, a.tol)
        status = "OK" if ok else "FAIL"
        if not ok and csv in MODEL_TOL:
            ok, note = compare(out, ref, MODEL_TOL[csv])
            status = "OK, within optimiser tolerance" if ok else "FAIL"
            note += f" (allowed {MODEL_TOL[csv]:g}; see MODEL_TOL)"
        ok_all &= ok
        print(f"[{status}] {csv:36s} vs S1 Data '{sheet}': {note}")
    import checklists
    for sheet, rows in [("STROBE", checklists.STROBE),
                        ("TRIPOD_AI", checklists.TRIPOD)]:
        ref = book[sheet].astype(str)
        ok = pd.DataFrame(rows, columns=ref.columns).astype(str).equals(ref)
        ok_all &= ok
        print(f"[{'OK' if ok else 'FAIL'}] checklists.py {sheet:27s} vs S1 Data "
              f"'{sheet}': {len(rows)} items")
    print("ALL MATCH" if ok_all else "SOME CHECKS FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
