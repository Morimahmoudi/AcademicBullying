"""Redraw Figs 1-4, S1 Fig and S2 Fig of the manuscript from the CSV files
written by analysis_pipeline.py, and write the values plotted in each figure.

    python make_figures.py --outdir output --figdir figures --datadir figure_data

Reads only the pipeline outputs (no survey records). Every plotted value
comes from those CSV files; the only fixed content is the layout: colours,
the short "administrative lever" label under each contextual behaviour in
Fig 1, the boxes of the S1 Fig flow diagram, and the row order of the
contextual panels of Fig 3 and S2 Fig, which follows the published figures.

This script was written for the deposit after the revision, to make the
figures reproducible from the deposited outputs. The published PNGs are
kept in figures/published/ for comparison.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NAVY = "#2c3e5a"
ORANGE = "#b5522a"
GREEN = "#3a8068"
PURPLE = "#7b55a8"
GREY = "#9a9a9a"
ROLE_COLOURS = {
    "Principal Investigator": NAVY,
    "Department Chair": ORANGE,
    "Group Leader": GREEN,
    "Lab Supervisor": PURPLE,
}
LEVER = {
    "Encouraged mistreatment": "departmental standing",
    "Position threat": "appointment",
    "Unfair recommendation": "reference letter",
    "Funding threat": "project funding",
    "Authorship violation": "authorship",
    "Unacknowledged data use": "data custody",
    "Prolonged lab stay": "trainee's timeline",
    "IP violation": "IP assignment",
    "Forced rights waiver": "contracts",
    "Visa threat": "visa sponsorship",
}
# Row order of the contextual panels in Fig 3, as published.
FIG3_CONTEXTUAL_ORDER = [
    "Encouraged mistreatment", "Position threat", "Unfair recommendation",
    "Funding threat", "Authorship violation", "Prolonged lab stay",
    "Unacknowledged data use", "IP violation", "Visa threat",
    "Forced rights waiver",
]

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def is_tepper(scale):
    return str(scale).startswith("Tepper")


def fmt_q(q):
    return "q<0.001" if q < 0.001 else f"q={q:.3f}"


# --------------------------------------------------------------------- Fig 1
def fig1(out, path):
    t1 = pd.read_csv(os.path.join(out, "Table1_endorsement.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.8))
    panels = [
        (axes[0], t1[t1.Scale.map(is_tepper)], NAVY,
         "Interpersonal hostility  (15 items, Tepper scale)",
         "expressive conduct \u2014 needs no institutional instrument", False),
        (axes[1], t1[~t1.Scale.map(is_tepper)], ORANGE,
         "Contextual sabotage  (10 items)",
         "instrumental conduct \u2014 needs an administrative lever", True),
    ]
    for ax, d, col, title, sub, lever in panels:
        d = d.sort_values("pct", ascending=True).reset_index(drop=True)
        y = np.arange(len(d))
        ax.hlines(y, 0, d.pct, color=col, alpha=0.3, lw=1.2)
        ax.hlines(y, d.lo, d.hi, color=col, lw=2.5)
        ax.plot(d.pct, y, "o", color=col, mec="white", ms=6)
        for yi, p, h in zip(y, d.pct, d.hi):
            ax.text(h + 1.0, yi, f"{p:.0f}", va="center", color=col, fontsize=9)
        if lever:
            ax.set_yticks(y, d.Behaviour)
            for yi, b in zip(y, d.Behaviour):
                ax.annotate(LEVER.get(b, ""), (0, yi), xytext=(-6, -12),
                            textcoords="offset points", ha="right",
                            va="center", fontsize=8.5, style="italic",
                            color="grey", annotation_clip=False)
        else:
            ax.set_yticks(y, d.Behaviour)
        ax.tick_params(axis="y", length=3)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Episodes in which endorsed (%)")
        ax.set_title(title + "\n", loc="left", color=col, fontsize=11)
        ax.text(0, 1.012, sub, transform=ax.transAxes, color="#555555",
                fontsize=9)
    fig.tight_layout(w_pad=2)
    fig.savefig(path)
    plt.close(fig)
    return {"Fig1_data": t1[["Behaviour", "Item", "Scale", "N_analysed",
                             "n_endorsed", "pct", "lo", "hi"]]}


# --------------------------------------------------------------------- Fig 2
def fig2(out, path):
    t1 = pd.read_csv(os.path.join(out, "Table1_endorsement.csv"))
    t2 = pd.read_csv(os.path.join(out, "Table2_role.csv"))
    s2 = pd.read_csv(os.path.join(out, "S2_homogeneity_tests.csv"))
    s2 = s2[s2.Stratifier == "Perpetrator role"].set_index("Behaviour")
    pooled = t1.set_index("Behaviour").pct
    tep = s2[s2.Scale.map(is_tepper)].sort_values("spread_pp", ascending=False)
    con = s2[~s2.Scale.map(is_tepper)].sort_values("spread_pp", ascending=False)
    n_sig_t = int((tep.q_BH < 0.05).sum())
    n_sig_c = int((con.q_BH < 0.05).sum())
    fig, axes = plt.subplots(
        2, 1, figsize=(9, 9.5), sharex=True,
        gridspec_kw={"height_ratios": [len(tep), len(con)]})
    titles = [
        f"Interpersonal hostility (Tepper items): role differences in only "
        f"{n_sig_t} of {len(tep)} behaviours",
        f"Contextual sabotage: role differences in {n_sig_c} of {len(con)} "
        f"behaviours, tracking the lever each role controls",
    ]
    offs = dict(zip(ROLE_COLOURS, [-0.25, -0.08, 0.08, 0.25]))
    for ax, s, title in zip(axes, [tep, con], titles):
        beh = list(s.index)
        for i, b in enumerate(beh):
            ax.axhline(i, color="#eeeeee", lw=0.8, zorder=0)
            ax.vlines(pooled[b], i - 0.4, i + 0.4, color=GREY, lw=1.3)
            for role, col in ROLE_COLOURS.items():
                r = t2[(t2.Behaviour == b) & (t2.Level == role)].iloc[0]
                yy = i + offs[role]
                ax.hlines(yy, r.lo_pct, r.hi_pct, color=col, lw=1.6)
                ax.plot(r.p_pct, yy, "o", color=col, mec="white", ms=5.5)
            q = s.loc[b, "q_BH"]
            ax.text(1.005, i, fmt_q(q), transform=ax.get_yaxis_transform(),
                    va="center", fontsize=9,
                    color="black" if q < 0.05 else GREY,
                    weight="bold" if q < 0.05 else "normal")
        ax.set_yticks(range(len(beh)), beh)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(len(beh) - 0.5, -0.7)
        ax.set_xlim(0, 100)
        ax.set_title(title, loc="left", fontsize=11)
    handles = [plt.Line2D([], [], color=c, marker="o", mec="white", label=r)
               for r, c in ROLE_COLOURS.items()]
    handles.append(plt.Line2D([], [], color=GREY, marker="|", ls="",
                              ms=14, label="All reports (pooled)"))
    axes[0].legend(handles=handles, loc="lower left", ncol=2, frameon=True,
                   facecolor="white", edgecolor="none", framealpha=0.9)
    axes[1].set_xlabel("Reports in which the behaviour was endorsed (%), "
                       "with 95% Wilson CI")
    fig.text(0.5, -0.005, "q: Benjamini\u2013Hochberg adjusted p for homogeneity "
             "across the four roles (125 tests across all stratifiers)",
             ha="center", fontsize=8.5, color="#444444")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    d = t2[["Behaviour", "Item", "Scale", "Level", "n", "k", "p_pct",
            "lo_pct", "hi_pct"]].rename(columns={"Level": "Role"})
    d = d.merge(pooled.rename("pooled_pct"), left_on="Behaviour",
                right_index=True)
    d = d.merge(s2[["spread_pp", "pval", "q_BH"]], left_on="Behaviour",
                right_index=True)
    return {"Fig2_data": d}


# --------------------------------------------------------------------- Fig 3
def _perf_panel(ax, d, order, metric, models, baseline):
    y = np.arange(len(order))
    for i in y:
        ax.axhline(i, color="#eeeeee", lw=0.8, zorder=0)
    for (name, col, mk), off in zip(models, [-0.12, 0.12]):
        m = d[d.Model == name].set_index("Behaviour").loc[order]
        ax.hlines(y + off, m[f"{metric}_lo"], m[f"{metric}_hi"], color=col,
                  lw=1.6)
        ax.plot(m[metric], y + off, mk, color=col, mec="white", ms=6)
    if baseline is not None:
        ax.vlines(baseline, y - 0.4, y + 0.4, color=GREY, lw=2.5)
    ax.set_ylim(len(order) - 0.5, -0.5)


def fig3(out, path):
    t3 = pd.read_csv(os.path.join(out, "Table3_contextual_performance.csv"))
    t4 = pd.read_csv(os.path.join(out, "Table4_tepper_performance.csv"))
    gb, lr = ("Gradient boosting (class-weighted)",
              "Logistic regression (class-weighted)")
    po, svm = ("Ordinal proportional-odds model",
               "One-vs-all linear SVM (nominal)")
    cmods = [(gb, NAVY, "o"), (lr, ORANGE, "s")]
    tmods = [(po, NAVY, "o"), (svm, ORANGE, "s")]
    first = t3[t3.Model == gb].set_index("Behaviour")
    corder = [b for b in FIG3_CONTEXTUAL_ORDER if b in first.index]
    corder += [b for b in first.index if b not in corder]
    torder = (t4[t4.Model == po].sort_values("qwk", ascending=False)
              .Behaviour.tolist())
    base4 = t4[t4.Model == "Majority-class baseline"].set_index("Behaviour")
    # behaviours where the boosted model is less accurate than always
    # predicting the majority class
    n_imb = int((first.accuracy < first.no_information_rate).sum())

    fig = plt.figure(figsize=(10, 11))
    gs = fig.add_gridspec(2, 3, height_ratios=[len(corder), len(torder)],
                          hspace=0.42, wspace=0.12)
    c_axes = [fig.add_subplot(gs[0, k]) for k in range(3)]
    specs = [
        ("accuracy", "Ordinary accuracy", first.loc[corder].no_information_rate.values, (0.4, 1)),
        ("balanced_accuracy", "Balanced accuracy", np.full(len(corder), 0.5), None),
        ("PR_AUC", "Area under precision\u2013recall curve", first.loc[corder].prevalence.values, (0, None)),
    ]
    for k, (ax, (metric, title, base, xl)) in enumerate(zip(c_axes, specs)):
        _perf_panel(ax, t3, corder, metric, cmods, base)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_yticks(range(len(corder)), corder if k == 0 else [])
        if xl:
            ax.set_xlim(*xl)
    c_axes[0].text(0, 1.18, "Contextual sabotage (10 binary behaviours): "
                   "demographics add little, and for the "
                   f"{n_imb}\nimbalanced behaviours the model is less accurate "
                   "than the majority-class rule",
                   transform=c_axes[0].transAxes, fontsize=11.5, va="bottom")
    h = [plt.Line2D([], [], color=c, marker=m, mec="white", label=n)
         for n, c, m in cmods]
    h.append(plt.Line2D([], [], color=GREY, marker="|", ls="", ms=14,
                        label="Baseline / chance level"))
    c_axes[1].legend(handles=h, loc="upper center", ncol=3, frameon=False,
                     bbox_to_anchor=(0.5, -0.07), fontsize=9)

    ax_q = fig.add_subplot(gs[1, 0:2])
    ax_m = fig.add_subplot(gs[1, 2])
    _perf_panel(ax_q, t4, torder, "qwk", tmods, None)
    ax_q.axvline(0, color=GREY, lw=1.5, zorder=0)
    ax_q.set_yticks(range(len(torder)), torder)
    ax_q.set_title("Quadratic weighted kappa   (0 = majority-class baseline)",
                   loc="left", fontsize=10.5)
    _perf_panel(ax_m, t4, torder, "mae", tmods,
                base4.loc[torder].mae.values)
    ax_m.set_yticks(range(len(torder)), [])
    ax_m.set_title("Mean absolute error\n(response categories)", loc="left",
                   fontsize=10.5)
    ax_q.text(0, 1.1, "Interpersonal hostility (15 ordinal Tepper items):\n"
              "neither specification improves on a majority-class baseline",
              transform=ax_q.transAxes, fontsize=11.5, va="bottom")
    h = [plt.Line2D([], [], color=c, marker=m, mec="white", label=n)
         for n, c, m in tmods]
    h.append(plt.Line2D([], [], color=GREY, marker="|", ls="", ms=14,
                        label="Majority-class baseline"))
    ax_q.legend(handles=h, loc="upper left", ncol=3, frameon=False,
                bbox_to_anchor=(0.0, -0.06), fontsize=9)
    fig.text(0.55, 0.035, "Points are means over 25 (contextual) or 15 (Tepper) "
             "cross-validation folds; bars are across-fold 95% confidence "
             "intervals.\nHigher is better except for mean absolute error, "
             "where lower is better.", ha="center", fontsize=8.5,
             color="#444444")
    fig.savefig(path)
    plt.close(fig)
    cc = ["Behaviour", "Model", "n", "prevalence", "no_information_rate"]
    for m in ("accuracy", "balanced_accuracy", "PR_AUC"):
        cc += [m, f"{m}_lo", f"{m}_hi"]
    tc = ["Behaviour", "Model", "n"]
    for m in ("qwk", "mae"):
        tc += [m, f"{m}_lo", f"{m}_hi"]
    return {"Fig3_contextual_data": t3[t3.Model.isin([gb, lr])][cc],
            "Fig3_tepper_data": t4[t4.Model.isin(
                [po, svm, "Majority-class baseline"])][tc]}


# --------------------------------------------------------------------- Fig 4
def fig4(out, path):
    t5 = pd.read_csv(os.path.join(out, "Table5_escalation.csv"))
    t1 = pd.read_csv(os.path.join(out, "Table1_endorsement.csv"))
    scale = t1.set_index("Behaviour").Scale
    rows = []  # (label, kind, record)
    for b, g in t5.groupby("Behaviour", sort=False):
        rows.append((b, "head", None))
        for _, r in g.sort_values("k").iterrows():
            rows.append((r.Profile, "row", r))
        rows.append(("", "gap", None))
    rows = rows[:-1]
    fig, ax = plt.subplots(figsize=(13, 0.33 * len(rows) + 1.2))
    col = NAVY
    for i, (lab, kind, r) in enumerate(rows):
        if kind == "head":
            col = NAVY if is_tepper(scale.get(lab, "")) else ORANGE
            ax.text(-0.02, i, lab, transform=ax.get_yaxis_transform(),
                    ha="right", va="center", weight="bold", color=col,
                    fontsize=11)
            ax.axhline(i, color="#e5e5e5", lw=0.8)
        elif kind == "row":
            ax.hlines(i, r.lo, r.hi, color=col, lw=2)
            ax.plot(r.pct, i, "o", color=col, mec="white", ms=7)
            ax.text(-0.02, i, lab, transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=9.5,
                    color="black" if r.k == 1 else "#444444")
            sig = pd.notna(r.delta) and (r.delta_lo > 0 or r.delta_hi < 0)
            d = ("\u2014" if pd.isna(r.delta) else
                 f"{r.delta:+.1f} [{r.delta_lo:+.1f}, {r.delta_hi:+.1f}]")
            for x, txt, kw in [
                (1.02, f"{int(r.N)}", {"color": "#444444"}),
                (1.16, d, {"color": "black" if sig else GREY,
                           "weight": "bold" if sig else "normal"}),
                (1.42, f"{r.stability:.2f}",
                 {"color": "black" if r.stability >= 0.75 else GREY}),
            ]:
                ax.text(x, i, txt, transform=ax.get_yaxis_transform(),
                        va="center", fontsize=9.5, **kw)
    for x, txt in [(1.02, "n"), (1.16, "\u0394 vs parent, pp [bootstrap 95% CI]"),
                   (1.42, "selection\nstability")]:
        ax.text(x, -1.1, txt, transform=ax.get_yaxis_transform(),
                va="bottom", fontsize=9.5)
    ax.set_ylim(len(rows) - 0.4, -1)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Episodes in which the behaviour was endorsed (%), "
                  "95% Wilson CI")
    n_beh = t5.Behaviour.nunique()
    ax.text(-0.3, 1.09, "Adding demographic attributes to a profile does not "
            "reliably raise endorsement", transform=ax.transAxes, fontsize=12)
    ax.text(-0.3, 1.055, f"greedy chains for the {n_beh} behaviours of the "
            "originally submitted intersectional table; indentation = profile "
            "depth", transform=ax.transAxes, fontsize=9.5, color="#555555")
    fig.savefig(path)
    plt.close(fig)
    return {"Fig4_data": t5}


# ------------------------------------------------------------------- S1 Fig
def s1fig(out, path):
    fl = pd.read_csv(os.path.join(out, "S1_observation_flow.csv"))
    t1 = pd.read_csv(os.path.join(out, "Table1_endorsement.csv"))
    n = {r.Stage.strip(): int(r.n) for r in fl.itertuples()}

    def get(prefix):
        return next(v for k, v in n.items() if k.startswith(prefix))

    tep = t1[t1.Scale.map(is_tepper)].N_analysed
    ctx = t1[~t1.Scale.map(is_tepper)].N_analysed
    total, role = get("Survey records"), get("Perpetrator position within")
    any_item, analytic = get("Completed at least one"), get("ANALYTIC SET")
    no_pos, blank = get("Excluded: no perpetrator"), get("Excluded: blank")
    c_t = get("of which complete on all 15")
    c_c = get("of which complete on all 10")
    c_all = get("of which complete on all 25")
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def box(x, y, w, h, text, col=NAVY, fill="white", size=11):
        ax.add_patch(matplotlib.patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
            ec=col, fc=fill, lw=1.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=size)

    def arrow(x0, y0, x1, y1, col=NAVY, dashed=False):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(
            arrowstyle="-|>", color=col, lw=1.5,
            ls="--" if dashed else "-"))

    box(0.5, 8.4, 5, 1.1, f"Survey records in deposited export\n"
        f"n = {total:,}\nall self-identified targets or witnesses")
    box(0.5, 6.7, 5, 1.1, "Perpetrator position within the four\n"
        f"supervisory roles analysed\nn = {role:,}")
    box(0.5, 5.0, 5, 1.1, "Completed at least one of the\n"
        f"25 behaviour items\nn = {any_item:,}")
    box(0.5, 3.3, 5, 1.1, f"ANALYTIC OBSERVATION SET\nn = {analytic:,}\n"
        "role and \u2265 1 behaviour item", col=ORANGE, fill="#f4ece5")
    for y0, y1 in [(8.4, 7.8), (6.7, 6.1), (5.0, 4.4)]:
        arrow(3, y0, 3, y1)
    grey = "#888888"
    for y, txt in [
            (6.8, f"Excluded: no perpetrator\nposition recorded\nn = {no_pos}"),
            (5.1, f"Excluded: blank on all\n25 behaviour items\nn = {blank}"),
            (3.4, "Excluded: items but no\nposition recorded\n"
                  f"n = {any_item - analytic}")]:
        box(6.2, y, 3.4, 0.9, txt, col=grey, size=10)
        arrow(5.5, y + 0.45, 6.2, y + 0.45, col=grey, dashed=True)
    box(0.2, 1.4, 3.9, 1.1, "Tepper items (15, ordinal 1\u20135)\n"
        f"complete on all 15: n = {c_t:,}\n"
        f"per item: {tep.min():,}\u2013{tep.max():,}", col=ORANGE, size=10)
    box(4.3, 1.4, 3.9, 1.1, "Contextual items (10, binary)\n"
        f"complete on all 10: n = {c_c:,}\n"
        f"per item: {ctx.min():,}\u2013{ctx.max():,}", col=ORANGE, size=10)
    arrow(2, 3.3, 2, 2.5, col=ORANGE)
    arrow(4.6, 3.3, 5.6, 2.5, col=ORANGE)
    ax.text(4, 1.0, f"Complete on all 25 items: n = {c_all:,}", ha="center",
            fontsize=10)
    ax.text(0.2, 0.3, "Items were administered only after a respondent "
            "identified as a target or witness; no\nnon-exposed comparison "
            "group exists in this design. Denominators therefore differ by "
            "item.", fontsize=9, color="#555555")
    ax.set_title("Observation flow, deposited export to analytic set",
                 loc="left")
    fig.savefig(path)
    plt.close(fig)
    rng = pd.DataFrame([
        {"Stage": "Tepper items: per-item analytic N, min", "n": tep.min()},
        {"Stage": "Tepper items: per-item analytic N, max", "n": tep.max()},
        {"Stage": "Contextual items: per-item analytic N, min", "n": ctx.min()},
        {"Stage": "Contextual items: per-item analytic N, max", "n": ctx.max()}])
    return {"S1_Fig_data": pd.concat([fl, rng], ignore_index=True)}


# ------------------------------------------------------------------- S2 Fig
def s2fig(out, path):
    cb = pd.read_csv(os.path.join(out, "S4_confusion_binary.csv"))
    co = pd.read_csv(os.path.join(out, "S4_confusion_ordinal.csv"))
    order = [b for b in FIG3_CONTEXTUAL_ORDER if b in set(cb.Behaviour)]
    cb = cb.set_index("Behaviour").loc[order].reset_index()
    pc = [f"Pred_{k}" for k in range(1, 6)]
    pooled = co.groupby("Observed_category")[pc].sum()
    rowpct = pooled.div(pooled.sum(axis=1), axis=0) * 100
    obs_share = pooled.sum(axis=1) / pooled.values.sum() * 100
    pred_share = pooled.sum(axis=0) / pooled.values.sum() * 100

    fig = plt.figure(figsize=(9, 11.5))
    gs = fig.add_gridspec(3, 5, height_ratios=[1, 1, 1.5], hspace=0.9,
                          wspace=0.5)
    vmax = cb[["TN", "FP", "FN", "TP"]].values.max()
    for i, r in cb.iterrows():
        ax = fig.add_subplot(gs[i // 5, i % 5])
        m = np.array([[r.TN, r.FP], [r.FN, r.TP]])
        ax.imshow(m, cmap="Blues", vmin=0, vmax=vmax)
        for (a, b), v in np.ndenumerate(m):
            ax.text(b, a, f"{v}", ha="center", va="center", fontsize=9,
                    color="white" if v > 0.6 * vmax else "black")
        ax.set_xticks([0, 1], ["No", "Yes"])
        ax.set_yticks([0, 1], ["No", "Yes"])
        title = r.Behaviour
        if len(title) > 16:
            title = title.replace(" ", "\n", 1)
        ax.set_title(title, fontsize=9.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if i % 5 == 0:
            ax.set_ylabel("observed")
        if i >= 5:
            ax.set_xlabel("predicted")
    ax = fig.add_subplot(gs[2, 0:3])
    ax.imshow(rowpct.values, cmap="Blues", vmin=0, vmax=100)
    for (a, b), v in np.ndenumerate(rowpct.values):
        ax.text(b, a, f"{v:.0f}", ha="center", va="center", fontsize=9,
                color="white" if v > 60 else "black")
    ax.set_xticks(range(5), range(1, 6))
    ax.set_yticks(range(5), range(1, 6))
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("predicted category")
    ax.set_ylabel("observed category")
    ax.set_title("All 15 Tepper items pooled, OVA linear SVM\n"
                 "(row-normalised, % of each observed category)",
                 loc="left", fontsize=10)
    ax = fig.add_subplot(gs[2, 3:5])
    x = np.arange(1, 6)
    ax.bar(x - 0.2, obs_share.values, 0.4, color=GREY, label="observed")
    ax.bar(x + 0.2, pred_share.values, 0.4, color=NAVY, label="predicted")
    ax.set_xticks(x)
    ax.set_xlabel("response category")
    ax.set_ylabel("share of responses (%)")
    ax.legend(frameon=False)
    ax.set_title("Predictions collapse onto the\nmodal categories",
                 loc="left", fontsize=10)
    fig.suptitle("Pooled out-of-fold confusion matrices (5-fold "
                 "cross-validation)", y=0.97)
    fig.text(0.5, 0.925, "Top two rows: the 10 binary contextual behaviours, "
             "class-weighted gradient boosting, counts of observations.\n"
             "Response categories: 1 = cannot remember, 2 = very seldom, "
             "3 = occasionally, 4 = moderately often, 5 = very often.",
             ha="center", fontsize=8.5, color="#555555")
    fig.savefig(path)
    plt.close(fig)
    pooled_df = pooled.reset_index()
    pooled_df["observed_share_pct"] = obs_share.values
    pooled_df = pd.concat([pooled_df, pd.DataFrame(
        [{"Observed_category": "predicted_share_pct",
          **dict(zip(pc, pred_share.values))}])], ignore_index=True)
    return {"S2_Fig_binary_data": cb, "S2_Fig_tepper_pooled_data": pooled_df}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outdir", default="output",
                    help="folder with the pipeline's CSV outputs")
    ap.add_argument("--figdir", default="figures")
    ap.add_argument("--datadir", default="figure_data",
                    help="where to write the values plotted in each figure")
    a = ap.parse_args()
    os.makedirs(a.figdir, exist_ok=True)
    os.makedirs(a.datadir, exist_ok=True)
    jobs = [("Fig1", fig1), ("Fig2", fig2), ("Fig3", fig3), ("Fig4", fig4),
            ("S1_Fig", s1fig), ("S2_Fig", s2fig)]
    for name, f in jobs:
        p = os.path.join(a.figdir, f"{name}.png")
        for dname, d in f(a.outdir, p).items():
            d.to_csv(os.path.join(a.datadir, f"{dname}.csv"), index=False)
        print("wrote", p)


if __name__ == "__main__":
    main()
