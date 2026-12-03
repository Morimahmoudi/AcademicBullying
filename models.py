"""Authoritative predictive pipeline for the revised manuscript.

Two frameworks, one preprocessing path:
  * 10 binary contextual behaviours -> class-weighted gradient boosting and
    class-weighted logistic regression, benchmarked against a majority-class
    and a prevalence-matched random classifier.
  * 15 five-level ordinal Tepper items -> nominal one-vs-all linear SVM (the
    specification named in the original Methods) versus an ordinal
    proportional-odds model, evaluated with ordinal-appropriate measures.

All estimates come from repeated stratified cross-validation on the analytic
observation set; no observation contributes to both fitting and evaluation
within a fold.
"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats

from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, recall_score,
                             precision_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix,
                             cohen_kappa_score, mean_absolute_error)

FEATURES = ['role', 'gender', 'ethnicity', 'age', 'country']
SEED = 20261004


def design(an):
    """Demographic design frame; missing values become an explicit level."""
    X = an[FEATURES].copy()
    for c in FEATURES:
        X[c] = X[c].astype('object').where(X[c].notna(), 'Not recorded').astype(str)
    return X


def _ohe():
    return ColumnTransformer([('oh', OneHotEncoder(handle_unknown='ignore',
                                                   sparse_output=False), FEATURES)])


def binary_models():
    return {
        'Gradient boosting (class-weighted)':
            make_pipeline(_ohe(), HistGradientBoostingClassifier(
                class_weight='balanced', max_leaf_nodes=8, learning_rate=0.08,
                max_iter=250, l2_regularization=1.0, random_state=SEED)),
        'Logistic regression (class-weighted)':
            make_pipeline(_ohe(), LogisticRegression(
                class_weight='balanced', C=1.0, max_iter=5000, random_state=SEED)),
        'Majority-class baseline':
            make_pipeline(_ohe(), DummyClassifier(strategy='most_frequent')),
        'Prevalence-matched random baseline':
            make_pipeline(_ohe(), DummyClassifier(strategy='stratified',
                                                  random_state=SEED)),
    }


def _ci(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if v.size < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size)
    return (v.mean() - h, v.mean() + h)


def _ci_nb(v, n_folds, test_train_ratio):
    """Nadeau-Bengio corrected 95% interval for repeated-CV fold means.

    The folds of a repeated cross-validation share training data, so the naive
    t-interval in `_ci` treats dependent estimates as independent and is too
    narrow.  The corrected variance is (1/J + n_test/n_train) * s^2 with J the
    number of folds actually used.
    """
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if v.size < 2:
        return (np.nan, np.nan)
    se = np.sqrt((1.0 / v.size + test_train_ratio) * v.var(ddof=1))
    h = stats.t.ppf(0.975, v.size - 1) * se
    return (v.mean() - h, v.mean() + h)


def evaluate_binary(X, y, n_splits=5, n_repeats=5):
    """Repeated stratified CV metrics for every model, one behaviour."""
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                 random_state=SEED)
    folds = list(cv.split(X, y))
    out = []
    for name, mdl in binary_models().items():
        acc, bal, sen, spe, pre, f1s, roc, prc = ([] for _ in range(8))
        for tr, te in folds:
            m = mdl
            m.fit(X.iloc[tr], y.iloc[tr])
            pred = m.predict(X.iloc[te])
            yt = y.iloc[te]
            try:
                sc = m.predict_proba(X.iloc[te])[:, 1]
            except Exception:
                sc = None
            cm = confusion_matrix(yt, pred, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            acc.append(accuracy_score(yt, pred))
            bal.append(balanced_accuracy_score(yt, pred))
            sen.append(tp / (tp + fn) if tp + fn else np.nan)
            spe.append(tn / (tn + fp) if tn + fp else np.nan)
            pre.append(precision_score(yt, pred, zero_division=0))
            f1s.append(f1_score(yt, pred, zero_division=0))
            if sc is not None and len(np.unique(yt)) == 2:
                roc.append(roc_auc_score(yt, sc))
                prc.append(average_precision_score(yt, sc))
        rec = dict(Model=name, n=len(y), prevalence=float(y.mean()),
                   no_information_rate=float(max(y.mean(), 1 - y.mean())))
        for key, v in [('accuracy', acc), ('balanced_accuracy', bal),
                       ('sensitivity', sen), ('specificity', spe),
                       ('precision', pre), ('F1', f1s),
                       ('ROC_AUC', roc), ('PR_AUC', prc)]:
            arr = np.asarray(v, float)
            rec[key] = float(np.nanmean(arr)) if arr.size else np.nan
            lo, hi = _ci(arr) if arr.size else (np.nan, np.nan)
            rec[key + '_lo'], rec[key + '_hi'] = lo, hi
            lo, hi = _ci_nb(arr, arr.size, 1.0 / (n_splits - 1))
            rec[key + '_lo_nb'], rec[key + '_hi_nb'] = lo, hi
        rec['n_folds_ok'] = len(acc)
        out.append(rec)
    return pd.DataFrame(out)


def pooled_cm_binary(X, y, model_name='Gradient boosting (class-weighted)'):
    mdl = binary_models()[model_name]
    cvp = cross_val_predict(mdl, X, y, cv=StratifiedKFold(5, shuffle=True,
                                                          random_state=SEED))
    return confusion_matrix(y, cvp, labels=[0, 1])


# ----------------------------------------------------------------------------
# Ordinal Tepper items
# ----------------------------------------------------------------------------

def ova_svm():
    return make_pipeline(_ohe(), StandardScaler(with_mean=True),
                         OneVsRestClassifier(LinearSVC(C=1.0, max_iter=20000,
                                                       random_state=SEED)))


def ordinal_predict(Xtr, ytr, Xte, levels=(1, 2, 3, 4, 5)):
    """Proportional-odds prediction via the ordered-logit cumulative model.

    Fitted with statsmodels OrderedModel on the one-hot design; returns the
    modal-category assignment (the argmax of the predicted category
    probabilities) plus those probabilities.
    """
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop='first')
    A = enc.fit_transform(Xtr)
    B = enc.transform(Xte)
    keep = A.std(axis=0) > 0
    A, B = A[:, keep], B[:, keep]
    mod = OrderedModel(pd.Categorical(ytr.astype(int), categories=list(levels),
                                      ordered=True), A, distr='logit')
    res = mod.fit(method='lbfgs', disp=False, maxiter=600)
    P = res.model.predict(res.params, exog=B)
    cls = np.asarray(levels)[P.argmax(axis=1)]
    return cls, P


def evaluate_ordinal(X, y, n_splits=5, n_repeats=3, levels=(1, 2, 3, 4, 5)):
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                 random_state=SEED)
    res = {k: {m: [] for m in ('exact', 'within1', 'qwk', 'mae')}
           for k in ('Ordinal proportional-odds model',
                     'One-vs-all linear SVM (nominal)',
                     'Majority-class baseline')}
    yi = y.astype(int)
    n_failed = 0
    n_total = 0
    for tr, te in cv.split(X, yi):
        n_total += 1
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], yi.iloc[tr], yi.iloc[te]
        preds = {}
        try:
            preds['Ordinal proportional-odds model'] = ordinal_predict(Xtr, ytr, Xte, levels)[0]
        except Exception as exc:  # fold is dropped from the ordinal averages, but now counted and reported
            n_failed += 1
            warnings.warn(f"ordinal proportional-odds fit failed in fold {n_total}: {exc!r}")
            preds['Ordinal proportional-odds model'] = None
        m = ova_svm(); m.fit(Xtr, ytr)
        preds['One-vs-all linear SVM (nominal)'] = m.predict(Xte)
        maj = ytr.value_counts().idxmax()
        preds['Majority-class baseline'] = np.full(len(yte), maj)
        for k, p in preds.items():
            if p is None:
                continue
            p = np.asarray(p, float)
            res[k]['exact'].append(float((p == yte.to_numpy()).mean()))
            res[k]['within1'].append(float((np.abs(p - yte.to_numpy()) <= 1).mean()))
            res[k]['qwk'].append(cohen_kappa_score(yte, p.astype(int),
                                                   weights='quadratic',
                                                   labels=list(levels)))
            res[k]['mae'].append(mean_absolute_error(yte, p))
    rows = []
    for k, d in res.items():
        rec = dict(Model=k, n=len(y))
        for metric, v in d.items():
            arr = np.asarray(v, float)
            rec[metric] = float(np.nanmean(arr)) if arr.size else np.nan
            lo, hi = _ci(arr) if arr.size else (np.nan, np.nan)
            rec[metric + '_lo'], rec[metric + '_hi'] = lo, hi
            lo, hi = _ci_nb(arr, arr.size, 1.0 / (n_splits - 1))
            rec[metric + '_lo_nb'], rec[metric + '_hi_nb'] = lo, hi
        rec['n_folds_ok'] = len(d['exact'])
        rec['n_folds_failed'] = n_total - len(d['exact'])
        rows.append(rec)
    return pd.DataFrame(rows)


def pooled_cm_ordinal(X, y, levels=(1, 2, 3, 4, 5)):
    yi = y.astype(int)
    cvp = cross_val_predict(ova_svm(), X, yi,
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    return confusion_matrix(yi, cvp, labels=list(levels))
