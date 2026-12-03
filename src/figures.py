"""Report figures (static PNG, 300 dpi). Each group keeps the same colour in every figure
and every term; group names are written on the plots so colour is never the only cue."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import ALL_TERMS, TERM_NAMES

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GROUP_COLOURS = {
    "EPP": "#257de0", "SD": "#ec4647", "RENEW": "#f2a600", "GREEN_EFA": "#008a17",
    "GUE_NGL": "#ee7fac", "ECR": "#00b894", "ID": "#6a4ce2", "PFE": "#6a4ce2",
    "ESN": "#f47230", "NI": "#9c9c9c",
    # groups that only exist before 2019, coloured like their closest successor
    "ALDE": "#f2a600", "ENF": "#6a4ce2", "EFDD": "#8c6d31", "EFD": "#8c6d31",
    "IND_DEM": "#a0785a", "UEN": "#b07aa1", "ITS": "#4b3b8f",
}
GROUP_NAMES = {"EPP": "EPP", "SD": "S&D", "RENEW": "Renew", "GREEN_EFA": "Greens/EFA",
               "GUE_NGL": "The Left", "ECR": "ECR", "ID": "ID", "PFE": "PfE",
               "ESN": "ESN", "NI": "Non-attached",
               "ALDE": "ALDE", "ENF": "ENF", "EFDD": "EFDD", "EFD": "EFD",
               "IND_DEM": "IND/DEM", "UEN": "UEN", "ITS": "ITS"}
LABEL_COLOURS = {"group": "#257de0", "country": "#f47230", "party": "#00b894"}
LABEL_NAMES = {"group": "European group", "country": "Country", "party": "National party"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titlecolor": INK, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def svd_maps(maps, path=None):
    """maps: {term: (coords, labels_df, explained)}"""
    fig, axes = plt.subplots(1, len(maps), figsize=(3.6 * len(maps), 3.4))
    for ax, (term, (c, lab, ex)) in zip(np.atleast_1d(axes), maps.items()):
        g = lab.group.to_numpy()
        order = ["NI"] + [x for x in GROUP_COLOURS if x != "NI"]
        for grp in order:
            m = g == grp
            if m.any():
                ax.scatter(c[m, 0], c[m, 1], s=9, color=GROUP_COLOURS[grp], alpha=0.75,
                           linewidths=0.3, edgecolors="white", label=GROUP_NAMES[grp])
        groups = list(np.unique(g))
        pos = np.array([[np.median(c[g == x, 0]), np.median(c[g == x, 1])] for x in groups])
        for grp, (x, y) in zip(groups, _repel(pos, c)):
            ax.annotate(GROUP_NAMES[grp], (x, y), fontsize=7.5, color=INK, ha="center",
                        va="center", weight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        ax.margins(x=0.12, y=0.06)
        ax.set_title(f"Term {term}  ({ex[0]:.0%} + {ex[1]:.0%} of variance)", loc="left")
        ax.set_xlabel("Dimension 1")
        ax.set_ylabel("Dimension 2")
        ax.set_xticks([]); ax.set_yticks([])
    _save(fig, path)


def pca_component_pairs(maps, pairs=((0, 1), (0, 2), (1, 2)), path=None):
    """One row per term, one panel per pair of principal components, MEPs coloured by
    group. maps: {term: (coords with at least 3 columns, labels_df, explained)}."""
    fig, axes = plt.subplots(len(maps), len(pairs), figsize=(3.2 * len(pairs), 2.9 * len(maps)),
                             squeeze=False)
    order = ["NI"] + [x for x in GROUP_COLOURS if x != "NI"]
    for row, (term, (c, lab, ex)) in zip(axes, maps.items()):
        g = lab.group.to_numpy()
        groups = list(np.unique(g))
        for ax, (i, j) in zip(row, pairs):
            for grp in order:
                m = g == grp
                if m.any():
                    ax.scatter(c[m, i], c[m, j], s=6, color=GROUP_COLOURS[grp], alpha=0.75,
                               linewidths=0.2, edgecolors="white")
            pos = np.array([[np.median(c[g == x, i]), np.median(c[g == x, j])] for x in groups])
            for grp, (x, y) in zip(groups, _repel(pos, c[:, [i, j]])):
                ax.annotate(GROUP_NAMES[grp], (x, y), fontsize=6.5, color=INK, ha="center",
                            va="center", weight="bold",
                            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
            ax.margins(x=0.1, y=0.08)
            ax.set_xlabel(f"PC{i + 1} ({ex[i]:.0%})"); ax.set_ylabel(f"PC{j + 1} ({ex[j]:.0%})")
            ax.set_xticks([]); ax.set_yticks([])
        row[0].set_title(TERM_NAMES.get(term, term), loc="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, path)


def pca_80pct(by_dims, needed, target=0.8, path=None):
    """k-means AMI and silhouette by group and country at the number of components that
    explains `target` of the variance, one pair of bars per term."""
    col = f"dims_for_{target:.0%}"
    b = by_dims.merge(needed[["term", col]], on="term")
    b = b[b.dims == b[col]].sort_values("term")
    x, w = np.arange(len(b)), 0.36
    labels = [f"{TERM_NAMES.get(t, t)}\n({d} comp.)" for t, d in zip(b.term, b.dims)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.1))
    for ax, pre, title in [(a1, "kmeans_AMI_", "k-means AMI with label"),
                           (a2, "silhouette_", "Silhouette by label")]:
        for k, lab in enumerate(["group", "country"]):
            v = b[pre + lab].to_numpy()
            ax.bar(x + (k - 0.5) * w, v, w, color=LABEL_COLOURS[lab], label=LABEL_NAMES[lab])
            for xi, vi in zip(x + (k - 0.5) * w, v):
                ax.text(xi, vi + (0.015 if vi >= 0 else -0.015), f"{vi:.2f}", ha="center",
                        va="bottom" if vi >= 0 else "top", fontsize=6.5)
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.set_xticks(x, labels, fontsize=7); ax.grid(axis="x", visible=False)
        ax.set_title(f"{title} at {target:.0%} variance", loc="left")
    a1.set_ylim(0, 1.05); a2.set_ylim(-0.3, 0.55)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    _save(fig, path)


def resolution_sweep(sweeps, path=None):
    """sweeps: {term: DataFrame from community_detection.resolution_sweep}"""
    fig, axes = plt.subplots(1, len(sweeps), figsize=(3.6 * len(sweeps), 2.8), sharey=True)
    for ax, (term, s) in zip(np.atleast_1d(axes), sweeps.items()):
        ends = {col: s[f"AMI_{col}"].iloc[-1] for col in ["group", "party", "country"]}
        ys = _spread(list(ends.values()), gap=0.07)
        for (col, _), y in zip(ends.items(), ys):
            ax.plot(s.gamma, s[f"AMI_{col}"], color=LABEL_COLOURS[col], lw=2,
                    marker="o", ms=3.5, label=LABEL_NAMES[col])
            ax.annotate(LABEL_NAMES[col], (s.gamma.iloc[-1], y), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=7.5, color=INK2,
                        annotation_clip=False)
        ax.axvline(1.0, color=AXIS, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.3, 1, 3, 6]); ax.set_xticklabels(["0.1", "0.3", "1", "3", "6"])
        ax2 = ax.secondary_xaxis("top")
        ax2.set_xticks(s.gamma.iloc[::2]); ax2.set_xticklabels(s.n_communities.iloc[::2])
        ax2.tick_params(labelsize=7, colors=INK2, length=0)
        ax2.set_xlabel("communities found", fontsize=7.5, color=INK2)
        ax.set_title(f"Term {term}", loc="left")
        ax.set_xlabel("Resolution γ (log scale)")
        ax.set_ylim(0, 1)
        ax.set_xlim(0.08, 14)
    np.atleast_1d(axes)[0].set_ylabel("AMI with label (0 = chance)")
    _top_legend(fig, np.atleast_1d(axes)[0])
    _save(fig, path)


def policy_areas(tables, path=None):
    """tables: {term: DataFrame from community_detection.policy_areas}; dot plot, AMI group vs country."""
    tables = {k: v for k, v in tables.items()}
    all_labels = sorted(set().union(*[set(t.label) for t in tables.values()]))
    height = max(2.8, 0.2 * len(all_labels) + 1)
    fig, axes = plt.subplots(1, len(tables), figsize=(3.6 * len(tables), height), sharey=True)
    ypos = {lbl: i for i, lbl in enumerate(all_labels)}
    for ax, (term, t) in zip(np.atleast_1d(axes), tables.items()):
        t = t[~t.skipped.astype(bool)]
        for col, mk in [("group", "o"), ("country", "s")]:
            ax.scatter(t[f"AMI_{col}"], t.label.map(ypos), color=LABEL_COLOURS[col], s=28,
                       marker=mk, label=LABEL_NAMES[col], zorder=3, edgecolors="white",
                       linewidths=0.6)
        for lbl in all_labels:
            if lbl not in set(t.label):
                ax.text(0.02, ypos[lbl], "too few votes (< 300)", fontsize=7, color=INK2,
                        va="center")
        for _, r in t.iterrows():
            ax.plot([r.AMI_country, r.AMI_group], [ypos[r.label]] * 2, color=GRID, lw=1.5,
                    zorder=2)
        ax.set_title(f"Term {term}", loc="left")
        ax.set_xlim(0, 1)
        ax.set_xlabel("AMI with label (0 = chance)")
        ax.set_yticks(range(len(all_labels)))
        ax.set_yticklabels([_wrap(x) for x in all_labels], fontsize=7.5)
    _top_legend(fig, np.atleast_1d(axes)[0])
    _save(fig, path)


def splits(tables, path=None):
    """tables: {term: DataFrame from community_detection.splits_follow_nationality}"""
    order = [g for g in ["GUE_NGL", "GREEN_EFA", "SD", "ALDE", "RENEW", "EPP", "UEN", "ECR",
                         "IND_DEM", "EFD", "EFDD", "ITS", "ENF", "ID", "PFE", "ESN"]
             if any(g in set(t.group) for t in tables.values())]
    y_of = {g: i for i, g in enumerate(order[::-1])}
    fig, axes = plt.subplots(1, len(tables), figsize=(3.6 * len(tables), 2.8), sharey=True)
    for ax, (term, t) in zip(np.atleast_1d(axes), tables.items()):
        t = t[t.group != "ALL (pooled)"]
        y = t.group.map(y_of).to_numpy()
        ax.barh(y + 0.2, t.together_same_party, height=0.38, color="#257de0",
                label="same national party")
        ax.barh(y - 0.2, t.together_different_party, height=0.38, color="#f47230",
                label="different national party")
        for g in order:
            if g not in set(t.group):
                ax.text(0.02, y_of[g], "not in this term", fontsize=7, color=INK2, va="center")
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([GROUP_NAMES[g] for g in order[::-1]], fontsize=7.5)
        ax.set_xlim(0, 1)
        ax.set_title(f"Term {term}", loc="left")
        ax.set_xlabel("Share of pairs in the same community")
        ax.grid(axis="y", visible=False)
    _top_legend(fig, np.atleast_1d(axes)[0])
    _save(fig, path)


def _top_legend(fig, ax):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=7.5,
               bbox_to_anchor=(0.5, 1.0))


def _spread(ys, gap):
    """Move label y-positions apart so no two are closer than gap (keeps order)."""
    idx = np.argsort(ys)
    out = np.array(ys, float)
    for _ in range(50):
        moved = False
        for a, b in zip(idx[:-1], idx[1:]):
            if out[b] - out[a] < gap:
                mid = (out[a] + out[b]) / 2
                out[a], out[b] = mid - gap / 2, mid + gap / 2
                moved = True
        if not moved:
            break
    return out


def _repel(pos, coords, fx=0.13, fy=0.07):
    """Nudge overlapping text labels apart vertically (fractions of the data range)."""
    rx = np.ptp(coords[:, 0]); ry = np.ptp(coords[:, 1])
    p = pos.copy()
    for _ in range(100):
        moved = False
        for i in range(len(p)):
            for j in range(i + 1, len(p)):
                if abs(p[i, 0] - p[j, 0]) < fx * rx and abs(p[i, 1] - p[j, 1]) < fy * ry:
                    s_ = 1 if p[i, 1] >= p[j, 1] else -1
                    p[i, 1] += s_ * 0.02 * ry; p[j, 1] -= s_ * 0.02 * ry
                    moved = True
        if not moved:
            break
    lo, hi = coords[:, 0].min() + 0.07 * rx, coords[:, 0].max() - 0.07 * rx
    p[:, 0] = np.clip(p[:, 0], lo, hi)        # keep labels inside the axes
    return p


def _wrap(s, n=24):
    words, lines, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n and cur:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    return "\n".join(lines + [cur])


def _save(fig, path):
    fig.tight_layout()
    if path is not None:
        fig.savefig(path)
    return fig


def epp_pivot(by_half, power, path=None):
    """Left: per half-year, how often the EPP sides with the right bloc when the blocs
    disagree, and how often the right then wins. Right: share of votes each group could
    flip on its own, term 9 vs term 10."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw=dict(width_ratios=[1.35, 1]))
    h = by_half.reset_index(drop=True)
    x = np.arange(len(h))
    ax.plot(x, h.epp_with_right, color="#257de0", lw=2, marker="o", ms=3.5,
            label="EPP sides with the right bloc")
    ax.plot(x, h.right_wins_when_epp_joins, color="#f47230", lw=2, marker="o", ms=3.5,
            label="...and the right then wins")
    split = int(np.argmax(h.term.to_numpy() == 10))
    ax.axvline(split - 0.5, color=AXIS, lw=0.8, ls="--")
    ax.text(split - 0.4, 0.97, "2024 election", fontsize=7, color=INK2, va="top")
    ax.set_xticks(x[::2]); ax.set_xticklabels(h.half.iloc[::2], rotation=45, ha="right", fontsize=7)
    ax.set_ylim(0, 1); ax.set_ylabel("Share of votes where left\nand right blocs disagree")
    ax.set_title("EPP choices and their effect", loc="left")
    ax.legend(loc="lower left", fontsize=7)

    p = (power[power.group != "ESN"].set_index("group")
         [["pivotal_share_term9", "pivotal_share_term10"]].sort_values("pivotal_share_term10"))
    y = np.arange(len(p))
    ax2.barh(y + 0.2, p.pivotal_share_term9, height=0.38, color="#9dc8f7", label="Term 9")
    ax2.barh(y - 0.2, p.pivotal_share_term10, height=0.38, color="#1b64be", label="Term 10")
    names = {**GROUP_NAMES, "FAR": "ID / PfE"}
    ax2.set_yticks(y); ax2.set_yticklabels([names.get(g, g) for g in p.index], fontsize=7.5)
    ax2.set_xlabel("Share of votes the group could flip alone")
    ax2.set_title("Voting power", loc="left")
    ax2.grid(axis="y", visible=False)
    ax2.legend(loc="lower right", fontsize=7)
    _save(fig, path)


def dimensionality(by_half, path=None):
    h = by_half.dropna(subset=["dim1_share"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    x = np.arange(len(h))
    ax.errorbar(x, h.dim1_share, yerr=2 * h.dim1_sd, color="#257de0", lw=2, marker="o",
                ms=3.5, capsize=0)
    split = int(np.argmax(h.term.to_numpy() == 10))
    ax.axvline(split - 0.5, color=AXIS, lw=0.8, ls="--")
    ax.text(split - 0.4, 0.49, "2024 election", fontsize=7, color=INK2, va="top")
    ax.set_xticks(x); ax.set_xticklabels(h.half, rotation=45, ha="right", fontsize=7)
    ax.set_ylim(0.25, 0.5)
    ax.set_ylabel("Variance on dimension 1")
    ax.set_title("How one-dimensional is voting?", loc="left")
    _save(fig, path)


def svd_dimensions(curves, by_dims, target=0.8, path=None):
    """Left: cumulative variance by number of dimensions, one line per term. Right: AMI of
    k-means with group and country at 2, 3, 5, 10 dimensions and at the target variance;
    line = mean over terms, band = range."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.8))
    styles = ["-", "--", ":", "-.", (0, (5, 1))]
    for ls, (term, cv) in zip(styles, curves.groupby("term")):
        a1.plot(cv.dims, cv.cumulative, color=INK, ls=ls, lw=1.4, label=TERM_NAMES.get(term, term))
        d = int(np.searchsorted(cv.cumulative.to_numpy(), target) + 1)
        a1.plot(d, cv.cumulative.iloc[d - 1], "o", color=INK, ms=3.5)
    a1.axhline(target, color=AXIS, lw=0.8, ls="--")
    a1.set_xscale("log"); a1.minorticks_off()
    a1.set_xticks([1, 2, 5, 10, 30, 100, 300], ["1", "2", "5", "10", "30", "100", "300"])
    a1.set_ylim(0, 1); a1.set_xlabel("Dimensions kept"); a1.set_ylabel("Cumulative variance")
    a1.set_title("Variance explained", loc="left"); a1.legend(fontsize=7, loc="lower right")
    b = by_dims.copy()
    fixed = sorted(b.dims[b.dims <= 10].unique())
    b["step"] = b.groupby("term").dims.rank(method="first").astype(int) - 1
    labels = [str(d) for d in fixed] + [f"{target:.0%}"]
    for col in ["group", "country"]:
        st = b.groupby("step")[f"kmeans_AMI_{col}"].agg(["mean", "min", "max"])
        a2.fill_between(st.index, st["min"], st["max"], color=LABEL_COLOURS[col], alpha=0.18, lw=0)
        a2.plot(st.index, st["mean"], color=LABEL_COLOURS[col], marker="o", ms=3.5, lw=1.8,
                label=LABEL_NAMES[col])
    a2.set_xticks(range(len(labels)), labels)
    a2.set_ylim(0, 1); a2.set_xlabel("Dimensions kept (last: enough for 80% of variance)")
    a2.set_ylabel("AMI of k-means with label")
    a2.set_title("Group vs country as dimensions are added", loc="left"); a2.legend(fontsize=7)
    _save(fig, path)


def winning_coalitions(mix, top=10, path=None):
    """mix: group_mix from rq2.winning_party_coalitions. Which European groups the
    frequent winning party coalitions (largest size) come from, term 9 vs term 10."""
    m = mix.head(top).iloc[::-1]
    names = {**GROUP_NAMES, "FAR": "ID/PfE"}
    labels = [" + ".join(names.get(g, g) for g in s.split("+")) for s in m.groups]
    y = np.arange(len(m))
    fig, ax = plt.subplots(figsize=(6.2, 0.32 * len(m) + 1.2))
    ax.barh(y + 0.2, m.share_term9, height=0.38, color="#b9d3f2", label="2019-24")
    ax.barh(y - 0.2, m.share_term10, height=0.38, color="#257de0", label="2024-26")
    ax.set_yticks(y, labels, fontsize=8)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Share of frequent winning party coalitions (3 parties)")
    ax.set_title("Which groups the winning national-party coalitions come from", loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, path)


# --- All five terms (2004-2026) ----------------------------------------------------------
PAIR_ORDER = [("same group, same national party", "Same group,\nsame party"),
              ("same group, different country", "Same group,\ndifferent country"),
              ("different group, same country", "Different group,\nsame country"),
              ("different group, different country (baseline)", "Different group,\ndifferent country")]


def communities_over_terms(main, pairs, path=None):
    """Five terms. Left: AMI of the communities with group / party / country per term. Right: mean
    agreement of MEP pairs by what they share, per term."""
    import matplotlib.pyplot as plt
    x = np.arange(len(ALL_TERMS))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1, 1.6]})
    for col in ["group", "party", "country"]:
        y = [main[(main.term == t) & (main.label == col)].AMI.iloc[0] for t in ALL_TERMS]
        a.plot(x, y, color=LABEL_COLOURS[col], lw=2, marker="o", ms=5)
        a.annotate(LABEL_NAMES[col], (x[-1], y[-1]), xytext=(6, 0),
                   textcoords="offset points", va="center", fontsize=8, color=INK2,
                   annotation_clip=False)
    a.axvline(2.5, color=AXIS, lw=0.8, ls="--")
    a.text(2.5, 0.97, " HowTheyVote →", fontsize=7, color=INK2, va="top")
    a.text(2.5, 0.97, "VoteWatch ", fontsize=7, color=INK2, va="top", ha="right")
    a.set_xticks(x, [TERM_NAMES[t] for t in ALL_TERMS], fontsize=8)
    a.set_ylim(0, 1); a.set_xlim(-0.3, len(ALL_TERMS) - 0.3)
    a.set_ylabel("AMI with label (0 = chance)")
    a.set_title("Which label do the voting communities follow?", loc="left")
    width = 0.8 / len(ALL_TERMS)
    shades = ["#dbe8f8", "#b9d3f2", "#8bb8ec", "#5797e4", "#257de0"]
    for i, t in enumerate(ALL_TERMS):
        p = pairs[pairs.term == t].set_index("pair_type").mean_agreement
        vals = [p.get(k, np.nan) for k, _ in PAIR_ORDER]
        b.bar(np.arange(len(PAIR_ORDER)) + (i - (len(ALL_TERMS) - 1) / 2) * width, vals,
              width=width * 0.95, color=shades[i], label=TERM_NAMES[t])
    b.set_xticks(np.arange(len(PAIR_ORDER)), [lbl for _, lbl in PAIR_ORDER], fontsize=7.5)
    b.set_ylim(0.4, 1.09); b.set_yticks(np.arange(0.4, 1.01, 0.1))
    b.set_ylabel("Mean agreement of MEP pairs")
    b.set_title("How often two MEPs vote the same way", loc="left")
    b.legend(ncol=len(ALL_TERMS), fontsize=7, loc="upper right")
    return _save(fig, path)


def coalitions_over_terms(win_summary, pivot, power, path=None):
    """Left: share of winning party pairs that cross group lines. Middle: when left and
    right disagree, how often the EPP sides with the right, and how often the right wins
    with / without it. Right: share of contested votes each group could flip alone."""
    import matplotlib.pyplot as plt
    x = np.arange(len(ALL_TERMS))
    names = [TERM_NAMES[t] for t in ALL_TERMS]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 3.6))

    w = win_summary[win_summary["size"] == 2].set_index("term").reindex(ALL_TERMS)
    a.plot(x, w.cross_group, color=GROUP_COLOURS["EPP"], lw=2, marker="o", ms=5)
    a.set_ylim(0, 1)
    a.set_title("Winning party pairs that cross\ngroup lines", loc="left")
    a.set_ylabel("Share of frequent winning pairs")

    p = pivot[pivot.subset == "all contested votes"].set_index("term").reindex(ALL_TERMS)
    for col, lab, colour in [("epp_with_right", "EPP sides\nwith right", INK),
                             ("right_wins_when_epp_joins", "Right wins,\nEPP with it",
                              GROUP_COLOURS["ECR"]),
                             ("right_wins_when_epp_against", "Right wins,\nEPP against",
                              GROUP_COLOURS["SD"])]:
        b.plot(x, p[col], lw=2, marker="o", ms=5, color=colour)
        b.annotate(lab, (x[-1], p[col].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                   va="center", fontsize=7, color=INK2, annotation_clip=False)
    b.set_ylim(-0.02, 1)
    b.set_title("Left and right blocs disagree:\nthe EPP decides", loc="left")
    b.set_ylabel("Share of those votes")

    pw = power.set_index("group")
    lines = {"EPP": ["EPP"], "S&D": ["SD"], "ALDE / Renew": ["ALDE", "RENEW"],
             "Greens/EFA": ["GREEN_EFA"], "ECR": ["ECR"]}
    colours = {"EPP": "EPP", "S&D": "SD", "ALDE / Renew": "RENEW", "Greens/EFA": "GREEN_EFA",
               "ECR": "ECR"}
    ends = {}
    for lab, gs in lines.items():
        y = []
        for t in ALL_TERMS:
            vals = [pw.loc[g, f"pivotal_share_term{t}"] for g in gs
                    if g in pw.index and pd.notna(pw.loc[g, f"pivotal_share_term{t}"])]
            y.append(vals[0] if vals else np.nan)
        y = np.array(y)
        ok = ~np.isnan(y)
        c.plot(x[ok], y[ok], lw=2, marker="o", ms=5, color=GROUP_COLOURS[colours[lab]])
        ends[lab] = y[ok][-1]
    for (lab, y_end), y_lab in zip(ends.items(), _spread(list(ends.values()), 0.035)):
        c.annotate(lab, (x[-1], y_end), xytext=(x[-1] + 0.15, y_lab), textcoords="data",
                   va="center", fontsize=7, color=INK2, annotation_clip=False)
    c.set_ylim(0, None)
    c.set_title("Votes a group could flip by\nswitching sides alone", loc="left")
    c.set_ylabel("Share of contested votes")
    for ax in (a, b, c):
        ax.set_xticks(x, names, fontsize=7.5, rotation=0)
        ax.set_xlim(-0.3, len(ALL_TERMS) - 0.3)
        ax.axvline(2.5, color=AXIS, lw=0.8, ls="--")
    return _save(fig, path)


def switchers_over_terms(terms_table, path=None):
    """AUC per term with its cluster-bootstrap 95% CI; 0.5 = switchers vote like stayers."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    titles = {"leave": "Leavers: disloyal to their group before leaving?",
              "join": "Joiners: already voting with their future group?"}
    x = np.arange(len(ALL_TERMS))
    for ax, test in zip(axes, ["leave", "join"]):
        t = terms_table[terms_table.test == test].set_index("term").reindex(ALL_TERMS)
        ok = t.AUC.notna().to_numpy()
        ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
        ax.errorbar(x[ok], t.AUC[ok], yerr=[t.AUC[ok] - t.CI_low[ok], t.CI_high[ok] - t.AUC[ok]],
                    fmt="o", color=GROUP_COLOURS["EPP"], capsize=3, lw=1.5, ms=6)
        for xi, (auc, n) in enumerate(zip(t.AUC, t.events)):
            if pd.notna(auc):
                ax.annotate(f"n={int(n)}", (xi, 0.02), ha="center", fontsize=7, color=INK2)
        ax.set_xticks(x, [TERM_NAMES[s] for s in ALL_TERMS], fontsize=8)
        ax.set_xlim(-0.5, len(ALL_TERMS) - 0.5)
        ax.axvline(2.5, color=AXIS, lw=0.8, ls="--")
        ax.set_ylim(0, 1)
        ax.set_title(titles[test], loc="left")
    axes[0].set_ylabel("AUC vs stayers (0.5 = no difference)")
    return _save(fig, path)


def dimensionality_over_terms(dims, path=None):
    import matplotlib.pyplot as plt
    h = dims.dropna(subset=["dim1_share"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 3))
    x = np.arange(len(h))
    ax.errorbar(x, h.dim1_share, yerr=2 * h.dim1_sd, color=GROUP_COLOURS["EPP"], lw=2,
                marker="o", ms=3.5, capsize=0)
    for t in ALL_TERMS[1:]:
        first = np.argmax(h.term.to_numpy() == t)
        ax.axvline(first - 0.5, color=AXIS, lw=0.8, ls="--")
    for t in ALL_TERMS:
        idx = np.where(h.term.to_numpy() == t)[0]
        if len(idx):
            ax.text(idx.mean(), 0.53, TERM_NAMES[t], ha="center", fontsize=7.5,
                    color=INK2)
    ax.set_xticks(x[::2]); ax.set_xticklabels(h.half[::2], rotation=45, ha="right", fontsize=7)
    ax.set_ylim(0.15, 0.55)
    ax.set_ylabel("Variance on dimension 1")
    ax.set_title("How one-dimensional is voting? (500 random contested votes per half-year)",
                 loc="left")
    return _save(fig, path)
