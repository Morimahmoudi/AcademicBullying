Analysis code for deposit
=========================
Manuscript: Decomposing academic bullying: supervisory role structures contextual
sabotage but not interpersonal hostility (PONE-D-26-35975, revision 1)

Contents
  analysis_pipeline.py  end-to-end driver; writes one CSV per reported table
  prep.py               preprocessing and variable harmonisation
  stats_helpers.py      Wilson intervals, Fisher tests, Benjamini-Hochberg, bootstrap
  models.py             the two predictive specifications and their baselines
  checklists.py         STROBE and TRIPOD+AI checklist content

Input
  Results.xlsx, Sheet1 - the deposited survey export, 2041 records x 36 columns.
  This is the only input. No intermediate file is read or written.

Run
  python analysis_pipeline.py --input Results.xlsx --outdir output

Outputs (in output/)
  S1_observation_flow.csv           Table S1
  Table1_endorsement.csv            Table 1
  Table2_role.csv                   Table 2
  S2_homogeneity_tests.csv          Table S2
  S3_stratum_proportions.csv        Table S3
  Table3_contextual_performance.csv Table 3 and Table S4
  S4_confusion_binary.csv           Table S4, Figure S2
  Table4_tepper_performance.csv     Table 4 and Table S4
  S4_confusion_ordinal.csv          Table S4, Figure S2
  S5_profile_search.csv             Table S5
  Table5_escalation.csv             Table 5
  provenance.json                   seed, counts and package versions of the run

Random seed
  20261004, fixed for every cross-validation split, model fit and bootstrap.

Environment of the run reported in the manuscript
  Python 3.13.15, pandas 3.0.5, numpy 2.5.3, scipy 1.18.1, scikit-learn 1.9.1, statsmodels 0.15.0
  platform: Windows-11-10.0.26200-SP0

Expected runtime
  About 40 minutes on a single core, dominated by the 15 ordinal
  proportional-odds fits under repeated cross-validation.

Note on the superseded code
  The scripts previously deposited described a two-stage stacked random forest
  for the Tepper items and independent RUSBoost models for the contextual items,
  expected an input named Updated.xlsx, and derived subgroup percentages from
  model scores. They are superseded in full by this pipeline and are not used
  for any value in the revised manuscript.


Changes after review of revision 1 (24 Nov 2026)
  models.py       evaluate_binary / evaluate_ordinal now also write Nadeau-Bengio
                  corrected 95% intervals (columns *_lo_nb, *_hi_nb) next to the
                  naive across-fold t-intervals (*_lo, *_hi), which are unchanged;
                  n_folds_ok is recorded for every model, and n_folds_failed for the
                  ordinal model. A failed ordinal fit still drops that fold from the
                  item's averages, but it now raises a warning and is counted.
                  The ordinal_predict docstring now says "modal category" (argmax of
                  the predicted category probabilities), which is what the code does.
  stats_helpers.py  removed the unused boot_diff (2,000 resamples), to avoid confusion
                  with the 1,000-resample bootstrap used in the pipeline.
  prep.py         the observation-flow row "position outside the four analysed roles"
                  is now computed instead of hard-coded to 0, and the row "Completed at
                  least one of the 25 behaviour items" is labelled as counted over all
                  records (this is why it is one more than the analytic set).
  Existing output columns are unchanged: on synthetic data the old and new code give
  identical values in every shared column. The pipeline has NOT been re-run on
  Results.xlsx, so the values in S1 Data do not yet contain the new columns.
