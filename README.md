# Decomposing academic bullying: code and data

Code, data and outputs for

> Moss SE, Modares H, Sareh P, Assa H, Mahmoudi M. *Decomposing academic
> bullying: supervisory role structures contextual sabotage but not
> interpersonal hostility.* Submitted to PLOS ONE (manuscript
> PONE-D-26-35975, revision 1).

Running `run_all.sh` on the survey export rebuilds every table and figure
of the manuscript and its Supporting Information. It then checks the results
against the deposited S1 Data workbook. Fig 5 is a concept diagram with no
data behind it.

## Contents

| Path | What it is |
|---|---|
| `Results.xlsx` | The survey export analysed (sheet `Sheet1`, 2,041 records x 36 columns). It is the only input. It holds no names, contact details or free text. |
| `analysis_pipeline.py` | End-to-end driver. It writes one CSV per reported table to `output/`. |
| `prep.py` | Preprocessing and harmonisation of variables, and the observation flow. |
| `stats_helpers.py` | Wilson intervals, Fisher tests and Benjamini-Hochberg. |
| `models.py` | The two predictive specifications and their baselines, evaluated under repeated cross-validation. |
| `checklists.py` | Content of the STROBE and TRIPOD+AI checklists. |
| `s8_submitted_vs_observed.py` | Table S8: the percentages printed in the originally submitted tables against the observed proportions. |
| `export_analytic_dataset.py` | Writes the harmonised analytic dataset (`data/`). |
| `make_figures.py` | Draws Figs 1-4, S1 Fig and S2 Fig from `output/`, and writes the values plotted in each to `figure_data/` (see "Figures" below). |
| `verify_outputs.py` | Checks the SHA-256 of `Results.xlsx`, compares every table in `output/` with S1 Data, and compares the checklists with S1 Data. |
| `run_all.sh` | Runs all of the above in order. |
| `output/` | The tables written by the pipeline, plus `provenance.json` (seed, counts, package versions). |
| `data/analytic_dataset.csv` | The harmonised analytic set (1,393 records). Tepper items are scored 1-5 and contextual items 0/1. |
| `data/analytic_endorsed.csv` | The same records, with each item as 0/1 endorsement (Tepper score >= 3, contextual = Yes). |
| `data/submitted_original_tables.csv` | The stratum percentages and Ns as printed in the originally submitted manuscript, typed in. This is the only input that does not come from `Results.xlsx`. It is used for Table S8. |
| `figures/` | Figures drawn by `make_figures.py` (Fig1-4, S1_Fig, S2_Fig). |
| `figure_data/` | The values plotted in each figure, one CSV per figure or panel. |
| `figures/published/` | The figure files submitted with the manuscript and its Supporting Information. |
| `supporting/S1_Data.xlsx` | S1 Data: every generated table in one workbook, with codebook and checklists. |
| `README_deposit.txt` | Deposit notes: the output-to-table map, the seed, the environment and the changes made after review. |
| `legacy_matlab/` | MATLAB scripts deposited with the first submission. They are superseded and not used for any value in the revised manuscript (see `README_deposit.txt`). |

### Output-to-manuscript map

| File in `output/` | Manuscript |
|---|---|
| `S1_observation_flow.csv` | Table S1 |
| `Table1_endorsement.csv` | Table 1, Fig 1 |
| `Table2_role.csv` | Table 2, Fig 2 |
| `S2_homogeneity_tests.csv` | Table S2, q-values in Fig 2 |
| `S3_stratum_proportions.csv` | Table S3 |
| `Table3_contextual_performance.csv` | Table 3, Table S4, Fig 3 |
| `Table4_tepper_performance.csv` | Table 4, Table S4, Fig 3 |
| `S4_confusion_binary.csv`, `S4_confusion_ordinal.csv` | Table S4, S2 Fig |
| `S5_profile_search.csv` | Table S5 |
| `Table5_escalation.csv` | Table 5, Fig 4 |
| `S8_submitted_vs_observed.csv` | Table S8 |

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh
```

Or run the steps one at a time:

```bash
python analysis_pipeline.py --input Results.xlsx --outdir output
python s8_submitted_vs_observed.py --input Results.xlsx --outdir output
python export_analytic_dataset.py --input Results.xlsx --outdir data
python make_figures.py --outdir output --figdir figures --datadir figure_data
python verify_outputs.py --outdir output
```

The random seed is 20261004. It is fixed for every cross-validation split,
model fit and bootstrap. The pipeline takes 30-40 minutes. Most of that time
goes to the model fits under repeated cross-validation.

## Verification

`verify_outputs.py` checks a run against the deposited S1 Data workbook. The
deposited `output/` was produced by `analysis_pipeline.py` on 11 Dec 2026
(Linux, Python 3.13.18; see `output/provenance.json`). It is identical to
S1 Data and to the run reported in the manuscript (Windows, Python 3.13.15).
The differences are at most 1.4e-14, which is floating-point rounding.

The scripts were re-run from scratch on 19 Dec 2026 on another machine
(Linux, Python 3.13.0, the package versions in `requirements.txt`). The run
took 29 minutes. Results:

- Observation flow, Tables 1, 2 and 5, Tables S2, S3, S5 and S8, both
  confusion matrices and S1 and S2 Figs: identical, byte for byte or within
  1.4e-14.
- Table 3 (contextual models): one model row (logistic regression, Prolonged
  lab stay) differs by at most 8e-6. No printed value changes.
- Table 4 (Tepper models): the proportional-odds rows for two of the 15 items
  (Ridicule, Deception) differ by at most 0.0019. One value in S1 Data changes
  at two decimals: the Nadeau-Bengio upper limit of kappa for Deception,
  0.054 to 0.055. No value in the manuscript tables changes, and no
  conclusion does.

The cause of the Table 4 difference is the optimiser. Both models are fitted
with L-BFGS, and for some items the likelihood is nearly flat; for two folds
of Ridicule the Hessian is singular. The point where the optimiser stops then
depends on the machine's floating-point arithmetic. A single-threaded re-run
gives the same values, so threading is not the cause. `verify_outputs.py`
therefore allows a difference of 1e-4 for Table 3 and 5e-3 for Table 4, and
reports when it uses that allowance. Every other table must match within
1e-6.

## Figures

No plotting script was deposited with the manuscript. `make_figures.py` was
written for this deposit to draw Figs 1-4, S1 Fig and S2 Fig from the
pipeline outputs. Every plotted number is read from `output/`, and each
figure's values are also written to `figure_data/`. The only fixed content is
layout:

- colours;
- the short "administrative lever" labels under the contextual behaviours in
  Fig 1;
- the boxes of the S1 Fig flow diagram;
- the row order of the contextual panels in Fig 3 and S2 Fig, which follows
  the published figures.

Styling differs slightly from the files in `figures/published/`, but the
plotted values are the same. Every count in S1 Fig and S2 Fig was checked
against the published versions.

## What is not included

- **Country labels.** `Country` and `State` hold numeric survey-platform
  codes. Only 187 (United States) and 185 (United Kingdom) have been
  identified; all other codes are analysed as "Other/unspecified" (see the
  Codebook sheet of S1 Data).
- **The manuscript text.** The article will be published open access by
  PLOS ONE.

## Licence

Code: MIT. Data, outputs and figures: CC BY 4.0. See `LICENSE`. If you use
them, please cite the article (`CITATION.cff`).
