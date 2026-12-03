#!/usr/bin/env python3
"""Authoritative end-to-end analysis for:

  "Decomposing academic bullying: supervisory role structures contextual
   sabotage but not interpersonal hostility"

Run:   python analysis_pipeline.py --input Results.xlsx --outdir output

This is the single pipeline that generates every quantitative value in the
manuscript and its Supporting Information. It reads the deposited survey
export and writes one CSV per reported table plus a provenance record. There
is no intermediate file and no manual step.

Modules: prep.py (preprocessing), stats_helpers.py (interval estimation and
multiplicity control), models.py (predictive specifications).

Seed: 20261004, fixed for every resampling and model-fitting step.
"""
import argparse
import itertools
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
from scipy import stats as st
from scipy.stats import chi2_contingency

import models as M
import prep
import stats_helpers as sh

SEED = 20261004
ITEMS = prep.TEPPER + prep.CTX
STRATA = {'Perpetrator role': 'role', 'Perpetrator gender': 'gender',
          'Perpetrator ethnicity': 'ethnicity', 'Perpetrator age band': 'age',
          'Country stratum': 'country'}
LEVELS = {'role': prep.ROLES,
          'gender': ['Male', 'Female', 'Other/undisclosed'],
          'ethnicity': ['White', 'Asian', 'Middle Eastern', 'East Indian',
                        'Hispanic', 'Other/multiple'],
          'age': prep.AGES,
          'country': ['United States', 'United Kingdom', 'Other/unspecified']}
TABLE3_ITEMS = ['Expresses anger at me when he/she is mad for another reason',
                "Doesn't give me credit for jobs requiring a lot of effort",
                'Breaks promises he/she makes',
                'Took away my funding or threatened to take away my funding',
                'Violated authorship contribution guidelines',
                'Forced me to sign away my rights']


def item_table(an, end):
    rows = []
    for c in ITEMS:
        y = end[c]
        n, k = int(y.notna().sum()), int(y.sum())
        p, lo, hi = sh.wilson(k, n)
        rows.append(dict(Behaviour=prep.SHORT[c], Item=c,
                         Scale='Tepper (ordinal 1-5)' if c in prep.TEPPER else 'Contextual (binary)',
                         N_analysed=n, N_missing=len(an) - n, n_endorsed=k,
                         pct=100 * p, lo=100 * lo, hi=100 * hi,
                         mean_item_score=float(an[c].astype(float).mean())
                         if c in prep.TEPPER else np.nan))
    return pd.DataFrame(rows)


def conditional_table(an, end):
    recs = []
    for c in ITEMS:
        y = end[c]
        sc = 'Tepper' if c in prep.TEPPER else 'Contextual'
        recs.append(dict(Behaviour=prep.SHORT[c], Item=c, Scale=sc, Stratifier='Overall',
                         Level='All reports', OR=np.nan, pval=np.nan,
                         **sh.prop_row(pd.Series(True, index=an.index), y)))
        for sname, col in STRATA.items():
            for lev in LEVELS[col]:
                m = (an[col] == lev)
                orr, pv = sh.fisher_vs_complement(m, y)
                recs.append(dict(Behaviour=prep.SHORT[c], Item=c, Scale=sc, Stratifier=sname,
                                 Level=lev, OR=orr, pval=pv, **sh.prop_row(m, y)))
    cond = pd.DataFrame(recs)
    cond['q_BH'] = np.nan
    mask = cond['Stratifier'] != 'Overall'
    cond.loc[mask, 'q_BH'] = sh.bh_fdr(cond.loc[mask, 'pval'].to_numpy())
    cond[['p_pct', 'lo_pct', 'hi_pct']] = cond[['p', 'lo', 'hi']].astype(float) * 100
    return cond


def homogeneity_table(an, end):
    rows = []
    for c in ITEMS:
        y = end[c]
        for sname, col in STRATA.items():
            sub = pd.DataFrame({'y': y, 'g': an[col]}).dropna()
            sub = sub[sub['g'].isin(LEVELS[col])]
            ct = pd.crosstab(sub['g'], sub['y'])
            if ct.shape[0] < 2 or ct.shape[1] < 2:
                continue
            chi2, pv, dof, _ = chi2_contingency(ct.to_numpy())
            mn = sub.groupby('g')['y'].mean()
            rows.append(dict(Behaviour=prep.SHORT[c], Item=c,
                             Scale='Tepper' if c in prep.TEPPER else 'Contextual',
                             Stratifier=sname, chi2=chi2, dof=dof, pval=pv,
                             spread_pp=100 * (mn.max() - mn.min()), N=len(sub)))
    omni = pd.DataFrame(rows)
    omni['q_BH'] = sh.bh_fdr(omni['pval'].to_numpy())
    return omni


def enumerate_profiles(an, min_n=100):
    profiles, n_search = [], 0
    for k in range(1, 5):
        for vs in itertools.combinations(LEVELS, k):
            for levs in itertools.product(*[LEVELS[v] for v in vs]):
                n_search += 1
                m = np.ones(len(an), bool)
                for v, l in zip(vs, levs):
                    m &= (an[v] == l).to_numpy()
                if m.sum() >= min_n:
                    lab = ' \u00d7 '.join(('Age ' if v == 'age' else '') + l
                                          for v, l in zip(vs, levs))
                    profiles.append(dict(k=k, vars=vs, levels=levs, label=lab,
                                         mask=m, N=int(m.sum())))
    return profiles, n_search


def profile_table(an, end, profiles):
    recs = []
    for c in ITEMS:
        y = end[c].to_numpy(dtype=float)
        obs = ~np.isnan(y)
        for p in profiles:
            m = p['mask'] & obs
            n, kk = int(m.sum()), int(np.nansum(y[m]))
            if n < 100:
                continue
            pr, lo, hi = sh.wilson(kk, n)
            oth = (~p['mask']) & obs
            orr, pv = st.fisher_exact([[kk, n - kk],
                                       [int(np.nansum(y[oth])),
                                        int(oth.sum() - np.nansum(y[oth]))]])
            recs.append(dict(Behaviour=prep.SHORT[c], Item=c,
                             Scale='Tepper' if c in prep.TEPPER else 'Contextual',
                             k=p['k'], Profile=p['label'], N=n, n_endorsed=kk,
                             pct=100 * pr, lo=100 * lo, hi=100 * hi, OR=orr, pval=pv))
    prof = pd.DataFrame(recs)
    prof['q_BH'] = sh.bh_fdr(prof['pval'].to_numpy())
    return prof


def escalation_chains(an, end, profiles, masks, n_boot=1000):
    rng = np.random.default_rng(SEED)
    out = []
    for item in TABLE3_ITEMS:
        y = end[item].to_numpy(dtype=float)
        obs = ~np.isnan(y)
        Mo, yo, n = masks[:, obs], y[obs], int(obs.sum())
        W = rng.multinomial(n, np.full(n, 1 / n), size=n_boot).astype(float)
        cnt, pos = W @ Mo.T, (W * yo) @ Mo.T
        with np.errstate(invalid='ignore', divide='ignore'):
            PB = np.where(cnt > 0, pos / cnt, np.nan)

        def prop(i):
            m = profiles[i]['mask'] & obs
            return (np.nansum(y[m]) / m.sum(), int(m.sum())) if m.sum() >= 100 else (np.nan, 0)

        cur = max([i for i, p in enumerate(profiles) if p['k'] == 1],
                  key=lambda i: prop(i)[0])
        steps = [cur]
        while True:
            pv_, pl_ = profiles[cur]['vars'], profiles[cur]['levels']
            nxt = [i for i, p in enumerate(profiles) if p['k'] == len(pv_) + 1
                   and set(zip(pv_, pl_)) <= set(zip(p['vars'], p['levels']))]
            if not nxt:
                break
            best = max(nxt, key=lambda i: prop(i)[0])
            if not np.isfinite(prop(best)[0]):
                break
            steps.append(best)
            cur = best
        for s, i in enumerate(steps):
            m = profiles[i]['mask'] & obs
            pr, lo, hi = sh.wilson(int(np.nansum(y[m])), int(m.sum()))
            if s == 0:
                dobs = dlo = dhi = np.nan
                parent = '-'
                same = [j for j, p in enumerate(profiles) if p['k'] == 1]
            else:
                j = steps[s - 1]
                parent = profiles[j]['label']
                mp = profiles[j]['mask'] & obs
                dobs = 100 * (pr - np.nansum(y[mp]) / mp.sum())
                dlo, dhi = 100 * np.nanpercentile(PB[:, i] - PB[:, j], [2.5, 97.5])
                pv_, pl_ = profiles[j]['vars'], profiles[j]['levels']
                same = [jj for jj, p in enumerate(profiles) if p['k'] == s + 1
                        and set(zip(pv_, pl_)) <= set(zip(p['vars'], p['levels']))]
            sel = PB[:, same]
            stab = float(np.mean(np.nanargmax(np.where(np.isnan(sel), -1, sel), axis=1)
                                 == same.index(i)))
            out.append(dict(Behaviour=prep.SHORT[item], Item=item, k=s + 1,
                            Profile=profiles[i]['label'], N=int(m.sum()), pct=100 * pr,
                            lo=100 * lo, hi=100 * hi, Parent=parent, delta=dobs,
                            delta_lo=dlo, delta_hi=dhi, n_candidates=len(same),
                            stability=stab))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', default='Results.xlsx')
    ap.add_argument('--outdir', default='output')
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)

    raw = prep.load_raw(a.input)
    df = prep.harmonise(raw)
    an = prep.analytic(df)
    end = prep.endorsed(an)
    assert len(raw) == 2041 and len(an) == 1393, (len(raw), len(an))

    prep.flow(raw, df, an).to_csv(out / 'S1_observation_flow.csv', index=False)
    item_table(an, end).to_csv(out / 'Table1_endorsement.csv', index=False)
    cond = conditional_table(an, end)
    cond.to_csv(out / 'S3_stratum_proportions.csv', index=False)
    cond[cond['Stratifier'] == 'Perpetrator role'].to_csv(out / 'Table2_role.csv', index=False)
    homogeneity_table(an, end).to_csv(out / 'S2_homogeneity_tests.csv', index=False)

    X = M.design(an)
    rb, cmb = [], []
    for c in prep.CTX:
        y = end[c]
        ok = y.notna()
        Xc = X.loc[ok].reset_index(drop=True)
        yc = y[ok].astype(int).reset_index(drop=True)
        r = M.evaluate_binary(Xc, yc)
        r.insert(0, 'Behaviour', prep.SHORT[c])
        r.insert(1, 'Item', c)
        rb.append(r)
        cm = M.pooled_cm_binary(Xc, yc)
        cmb.append(dict(Behaviour=prep.SHORT[c], Item=c, TN=int(cm[0, 0]), FP=int(cm[0, 1]),
                        FN=int(cm[1, 0]), TP=int(cm[1, 1])))
        print(f'[contextual] {prep.SHORT[c]} done', flush=True)
    pd.concat(rb, ignore_index=True).to_csv(out / 'Table3_contextual_performance.csv', index=False)
    pd.DataFrame(cmb).to_csv(out / 'S4_confusion_binary.csv', index=False)

    ro, cmo = [], []
    for c in prep.TEPPER:
        y = an[c]
        ok = y.notna()
        Xc = X.loc[ok].reset_index(drop=True)
        yc = y[ok].astype(int).reset_index(drop=True)
        r = M.evaluate_ordinal(Xc, yc)
        r.insert(0, 'Behaviour', prep.SHORT[c])
        r.insert(1, 'Item', c)
        ro.append(r)
        cm = M.pooled_cm_ordinal(Xc, yc)
        for i in range(5):
            cmo.append(dict(Item=c, Behaviour=prep.SHORT[c], Observed_category=i + 1,
                            **{f'Pred_{j+1}': int(cm[i, j]) for j in range(5)}))
        print(f'[tepper] {prep.SHORT[c]} done', flush=True)
    pd.concat(ro, ignore_index=True).to_csv(out / 'Table4_tepper_performance.csv', index=False)
    pd.DataFrame(cmo).to_csv(out / 'S4_confusion_ordinal.csv', index=False)

    profiles, n_search = enumerate_profiles(an)
    masks = np.stack([p['mask'] for p in profiles]).astype(float)
    prof = profile_table(an, end, profiles)
    prof.to_csv(out / 'S5_profile_search.csv', index=False)
    escalation_chains(an, end, profiles, masks).to_csv(out / 'Table5_escalation.csv', index=False)

    json.dump(dict(seed=SEED, n_records=len(raw), n_analytic=len(an),
                   n_candidate_profiles=n_search, n_retained_profiles=len(profiles),
                   n_subgroup_estimates=len(prof),
                   python=sys.version, platform=platform.platform(),
                   pandas=pd.__version__, numpy=np.__version__, scipy=scipy.__version__,
                   sklearn=sklearn.__version__, statsmodels=statsmodels.__version__),
              open(out / 'provenance.json', 'w'), indent=1)
    print(f'\nWrote {len(list(out.glob("*.csv")))} tables to {out}/')


if __name__ == '__main__':
    main()
