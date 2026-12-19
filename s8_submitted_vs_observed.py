"""Table S8: the percentages reported in the originally submitted Tables 2
and 3, set against the observed conditional proportions for the same strata.

    python s8_submitted_vs_observed.py --input Results.xlsx --outdir output

Input besides the survey export: data/submitted_original_tables.csv, which
holds the percentage and N of each stratum exactly as printed in the
originally submitted manuscript (typed in, not computed). The observed side is
computed here from the analytic set with the same preprocessing, endorsement
rule and Wilson interval as analysis_pipeline.py.

Written for the deposit; it reproduces sheet S8_submitted_vs_observed of
S1 Data.
"""
import argparse
from pathlib import Path

import pandas as pd

import prep
import stats_helpers as sh

ITEM = {v: k for k, v in prep.SHORT.items()}
TOKEN = {  # stratum labels used in the submitted tables -> (variable, level)
    "PI": ("role", "Principal Investigator"),
    "USA": ("country", "United States"),
    "Male": ("gender", "Male"),
    "Female": ("gender", "Female"),
    "White": ("ethnicity", "White"),
}


def condition(token):
    token = token.strip()
    if token.startswith("Age "):
        return "age", token[4:].replace("\u2013", "-")
    return TOKEN[token]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", default="Results.xlsx")
    ap.add_argument("--submitted", default="data/submitted_original_tables.csv")
    ap.add_argument("--outdir", default="output")
    a = ap.parse_args()
    an = prep.analytic(prep.harmonise(prep.load_raw(a.input)))
    end = prep.endorsed(an)
    sub = pd.read_csv(a.submitted)
    rows = []
    for r in sub.itertuples(index=False):
        mask = pd.Series(True, index=an.index)
        for tok in r.Submitted_profile.split("\u00d7"):
            var, level = condition(tok)
            mask &= an[var] == level
        y = end.loc[mask, ITEM[r.Behaviour]].dropna()
        p, lo, hi = sh.wilson(float(y.sum()), len(y))
        rows.append(dict(Behaviour=r.Behaviour,
                         Submitted_profile=r.Submitted_profile,
                         Submitted_pct=r.Submitted_pct,
                         Submitted_N=r.Submitted_N,
                         Observed_pct=100 * float(p),
                         Observed_lo=100 * float(lo),
                         Observed_hi=100 * float(hi),
                         Observed_N=len(y),
                         Diff_pp=r.Submitted_pct - 100 * float(p)))
    out = pd.DataFrame(rows)
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    out.to_csv(Path(a.outdir) / "S8_submitted_vs_observed.csv", index=False)
    print(f"wrote {Path(a.outdir) / 'S8_submitted_vs_observed.csv'}; "
          f"mean |diff| {out.Diff_pp.abs().mean():.1f} pp, "
          f"max {out.Diff_pp.abs().max():.1f} pp")


if __name__ == "__main__":
    main()
