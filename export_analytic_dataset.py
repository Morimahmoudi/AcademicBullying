"""Write the harmonised analytic dataset used by every analysis.

    python export_analytic_dataset.py --input Results.xlsx --outdir data

It calls the same three preprocessing steps as analysis_pipeline.py
(prep.load_raw, prep.harmonise, prep.analytic) and the same endorsement rule
(prep.endorsed: Tepper item score >= 3, contextual item = Yes), and writes:

  analytic_dataset.csv   harmonised records of the analytic set
                         (one row per record, Tepper items scored 1-5,
                         contextual items 0/1)
  analytic_endorsed.csv  record id, the five stratifiers and every item as
                         0/1 endorsement (missing kept as empty)

This script was added for the deposit; it changes no analysis and no value
in the manuscript.
"""
import argparse
from pathlib import Path

import pandas as pd

import prep


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", default="Results.xlsx")
    ap.add_argument("--outdir", default="data")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    raw = prep.load_raw(a.input)
    an = prep.analytic(prep.harmonise(raw))
    an.to_csv(out / "analytic_dataset.csv", index=False)
    keys = an[["resp_id", "role", "gender", "ethnicity", "age", "country"]]
    pd.concat([keys, prep.endorsed(an)], axis=1).to_csv(
        out / "analytic_endorsed.csv", index=False)
    print(f"{len(raw)} records in, {len(an)} records in the analytic set; "
          f"wrote {out / 'analytic_dataset.csv'} and "
          f"{out / 'analytic_endorsed.csv'}")


if __name__ == "__main__":
    main()
