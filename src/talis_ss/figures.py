"""Figures 1-10 (PNG 600 dpi + PDF, Times New Roman). File names follow figures/<n>_<description>.png."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from .config import DOMAINS, Config

DOM = {"eco": "Environmental", "digital": "Digital tools", "content": "Content areas", "all3": "All three"}
STAGE = {"pre": "Initial preparation", "pd": "PD, last 12 months", "need": "Training need"}
TERM = {"pre_eco": "Initial: environmental", "pre_digital": "Initial: digital tools",
        "pre_content": "Initial: content areas", "pd_eco": "PD: environmental",
        "pd_digital": "PD: digital tools", "pd_content": "PD: content areas"}
COLORS = {"eco": "#2E7D32", "digital": "#1565C0", "content": "#EF6C00"}
ADJ_COL = {"good": "#1b7837", "fair": "#7fbf7b", "poor": "#f1a340", "insufficient": "#b2182b"}

NAMES = {
    1: "1_analysis_workflow",
    2: "2_sample_size_and_adjudication_by_system",
    3: "3_item_nonresponse_by_system",
    4: "4_preparation_development_and_needs_by_system",
    5: "5_system_average_preparation_development_and_needs",
    6: "6_number_of_domains_in_initial_preparation",
    7: "7_training_need_by_initial_preparation",
    8: "8_associations_with_self_efficacy_and_numeracy_practice",
    9: "9_system_specific_associations_with_self_efficacy",
    10: "10_leave_one_system_out_stability",
}

# Times New Roman for all text (journal style); Liberation Serif is the metric-compatible fallback.
# fonttype 42 embeds TrueType fonts in the PDF files; STIX keeps math text in a Times-like face.
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 9,
                     "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
DPI = 600


def _save(fig, outdir: Path, n: int) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    p = outdir / f"{NAMES[n]}.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    fig.savefig(p.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return p


def _avg_rows(cfg: Config) -> list[str]:
    names = cfg.names()
    return [names[c] for c in cfg["countries"]] + [v for k, v in names.items() if k.startswith("AVERAGE")]


def fig1_workflow(outdir: Path) -> Path:
    steps = [("Data", "TALIS Starting\nStrong 2024: staff\nand leader files"),
             ("1 Quality", "sample, adjudication,\nweights, non-response"),
             ("2 Measures", "three domains ×\npreparation / PD / need;\nself-efficacy, digital\nself-efficacy, numeracy"),
             ("3 Description", "weighted shares,\nprofiles, need by\npreparation (BRR)"),
             ("4 Models", "pooled, system FE,\nsenate weights,\nBRR SE"),
             ("5 Robustness", "R1-R8:\ncoding, controls,\nweights, systems,\nnumeracy index")]
    fig, ax = plt.subplots(figsize=(11.5, 2.2))
    ax.set_axis_off()
    w, gap = 1.75, 0.3
    for i, (h, t) in enumerate(steps):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0), w, 1.4, boxstyle="round,pad=0.03",
                                    fc="#eef3fb" if i else "#fdf2e3", ec="#4a6fa5"))
        ax.text(x + w / 2, 1.18, h, ha="center", va="center", fontweight="bold")
        ax.text(x + w / 2, 0.55, t, ha="center", va="center", fontsize=7.5)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.02, 0.7), xytext=(x + w + 0.02, 0.7),
                        arrowprops=dict(arrowstyle="->", color="#4a6fa5"))
    ax.set_xlim(-0.1, len(steps) * (w + gap))
    ax.set_ylim(-0.1, 1.6)
    return _save(fig, outdir, 1)


def fig2_sample(sample: pd.DataFrame, cfg: Config, outdir: Path) -> Path:
    s = sample.copy()
    s.index = s.index.map(cfg["countries"])
    s = s.sort_values("n_staff")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.barh(s.index, s["n_staff"], color=[ADJ_COL.get(a, "grey") for a in s["adjudication"]])
    for y, (n, m) in enumerate(zip(s["n_staff"], s["n_settings"])):
        ax.text(n + 30, y, f"{n:,} staff / {m} settings", va="center", fontsize=7)
    ax.set_xlabel("Pre-primary staff in the sample")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ADJ_COL.values()]
    ax.legend(handles, [f"adjudication: {k}" for k in ADJ_COL], frameon=False, fontsize=7, loc="lower right")
    ax.set_xlim(0, s["n_staff"].max() * 1.45)
    return _save(fig, outdir, 2)


def fig3_nonresponse(miss: pd.DataFrame, cfg: Config, outdir: Path) -> Path:
    m = miss.drop(index="ALL", errors="ignore") * 100
    m.index = m.index.map(cfg["countries"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(m.to_numpy(), cmap="Reds", vmin=0, vmax=40, aspect="auto")
    ax.set_xticks(range(m.shape[1]), m.columns, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(m.shape[0]), m.index, fontsize=7)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m.iat[i, j]:.0f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.03, label="% missing")
    return _save(fig, outdir, 3)


def fig4_heatmap(shares: pd.DataFrame, cfg: Config, outdir: Path) -> Path:
    cv = cfg.design["country_var"]
    s = shares[shares["domain"].isin(DOMAINS)].copy()
    s["col"] = s["stage"].map(STAGE) + ": " + s["domain"].map(DOM)
    s["row"] = s[cv].map(cfg.names())
    piv = s.pivot_table(index="row", columns="col", values="est") * 100
    cols = [STAGE[st] + ": " + DOM[d] for st in ("pre", "pd", "need") for d in DOMAINS]
    piv = piv.reindex(columns=[c for c in cols if c in piv.columns])
    piv = piv.reindex([r for r in _avg_rows(cfg) if r in piv.index])
    n_avg = sum(r.startswith(("TALIS SS average", "Average")) for r in piv.index)
    fig, ax = plt.subplots(figsize=(10, 0.38 * len(piv) + 2.4))
    im = ax.imshow(piv.to_numpy(), cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(piv.shape[1]), piv.columns, fontsize=7, rotation=40, ha="right")
    ax.set_yticks(range(piv.shape[0]), piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 60 else "black")
    ax.axhline(len(piv) - n_avg - 0.5, color="black", lw=1)
    for x in (2.5, 5.5):
        ax.axvline(x, color="white", lw=2)
    fig.colorbar(im, ax=ax, fraction=0.025, label="% of staff")
    return _save(fig, outdir, 4)


def fig5_average(shares: pd.DataFrame, cfg: Config, outdir: Path) -> Path:
    cv = cfg.design["country_var"]
    s = shares[(shares[cv] == "AVERAGE") & shares["domain"].isin(DOMAINS)]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    stages = ["pre", "pd", "need"]
    for k, d in enumerate(DOMAINS):
        sub = s[s["domain"] == d].set_index("stage").reindex(stages)
        x = np.arange(3) + (k - 1) * 0.25
        ax.bar(x, sub["est"] * 100, width=0.24, color=COLORS[d], label=DOM[d])
        ax.errorbar(x, sub["est"] * 100, yerr=1.96 * sub["se"] * 100, fmt="none",
                    ecolor="black", capsize=2, lw=0.8)
    ax.set_xticks(range(3), [STAGE[x] for x in stages])
    ax.set_ylabel(f"% of staff (95% CI)\n{cfg.names()['AVERAGE']}")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    return _save(fig, outdir, 5)


def fig6_profiles(prof: pd.DataFrame, cfg: Config, outdir: Path) -> Path:
    cv = cfg.design["country_var"]
    p = prof[prof["profile"].str.startswith("n=")]
    piv = p.pivot_table(index=cv, columns="profile", values="est") * 100
    piv = piv.sort_values("n=3")
    piv.index = piv.index.map(cfg.names())
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(piv) + 1.2))
    left = np.zeros(len(piv))
    cmap = ["#d9d9d9", "#9ecae1", "#4292c6", "#08306b"]
    for k, lab in enumerate(["none", "one", "two", "all three"]):
        col = f"n={k}"
        if col in piv:
            ax.barh(piv.index, piv[col], left=left, color=cmap[k], label=lab)
            left += piv[col].fillna(0).to_numpy()
    ax.set_xlabel("% of staff")
    ax.set_xlim(0, 100)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.08),
              title="Domains in initial preparation", fontsize=8, title_fontsize=8)
    return _save(fig, outdir, 6)


def fig7_need_by_pre(nbp: pd.DataFrame, cfg: Config, outdir: Path) -> Path:
    cv = cfg.design["country_var"]
    a = nbp[(nbp[cv] == "AVERAGE") & nbp["group"].isin(["pre=1", "pre=0"])]
    fig, ax = plt.subplots(figsize=(5.5, 3))
    for k, g in enumerate(["pre=0", "pre=1"]):
        sub = a[a["group"] == g].set_index("domain").reindex(DOMAINS)
        x = np.arange(len(DOMAINS)) + (k - 0.5) * 0.35
        ax.bar(x, sub["est"] * 100, width=0.34, color=["#bdbdbd", "#1565C0"][k],
               label=["not in initial preparation", "in initial preparation"][k])
        ax.errorbar(x, sub["est"] * 100, yerr=1.96 * sub["se"] * 100, fmt="none",
                    ecolor="black", capsize=2, lw=0.8)
    ax.set_xticks(range(len(DOMAINS)), [DOM[d] for d in DOMAINS])
    ax.set_ylabel("% with moderate/high need (95% CI)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, outdir, 7)


def _stars(q: float) -> str:
    if not np.isfinite(q):
        return ""
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""


def fig8_forest(pooled: pd.DataFrame, outdir: Path, contrasts: pd.DataFrame | None = None) -> Path:
    """Panel A: M1 coefficients of the six exposures; panel B: M2 contrasts of preparation in all
    three domains against none, one and two domains. 95% CI from BRR SE; stars mark
    Benjamini-Hochberg q-values in the pooled family of 79 tests."""
    m = pooled[(pooled["model"] == "M1_domains") & pooled["term"].isin(TERM)]
    outs = list(m["outcome"].unique())
    nrow = 2 if contrasts is not None and len(contrasts) else 1
    fig, axes = plt.subplots(nrow, len(outs), figsize=(4 * len(outs), 3 + 1.9 * (nrow - 1)),
                             squeeze=False, gridspec_kw={"height_ratios": [6, 3][:nrow]})
    for j, o in enumerate(outs):
        ax = axes[0, j]
        sub = m[m["outcome"] == o].set_index("term").reindex(list(TERM)).dropna(subset=["coef"])
        y = np.arange(len(sub))[::-1]
        ax.errorbar(sub["coef"], y, xerr=1.96 * sub["se"], fmt="o", color="#1565C0", capsize=2, ms=4)
        for yy, (_, r) in zip(y, sub.iterrows()):
            ax.annotate(_stars(r["q_fdr"]), (r["coef"] + 1.96 * r["se"], yy), xytext=(3, -1),
                        textcoords="offset points", va="center", fontsize=8)
        ax.axvline(0, color="grey", lw=0.8, ls="--")
        ax.set_yticks(y, [TERM[t] for t in sub.index] if j == 0 else [""] * len(y))
        olab = "General self-efficacy (z)" if o.startswith("Self-efficacy") else o
        ax.set_title(olab)
        ax.set_xlabel("M1 coefficient, SD units (95% CI)")
        ax.margins(x=0.12)
        if nrow == 2:
            c = contrasts[contrasts["outcome"] == o].set_index("contrast").reindex(["3 vs 0", "3 vs 1", "3 vs 2"])
            ax2 = axes[1, j]
            y2 = np.arange(len(c))[::-1]
            ax2.errorbar(c["est"], y2, xerr=1.96 * c["se"], fmt="s", color="#2E7D32", capsize=2, ms=4)
            for yy, (_, r) in zip(y2, c.iterrows()):
                ax2.annotate(_stars(r["q_fdr"]), (r["est"] + 1.96 * r["se"], yy), xytext=(3, -1),
                             textcoords="offset points", va="center", fontsize=8)
            ax2.axvline(0, color="grey", lw=0.8, ls="--")
            ax2.set_yticks(y2, ["All three vs none", "All three vs one", "All three vs two"] if j == 0 else [""] * 3)
            ax2.set_ylim(-0.6, 2.6)
            ax2.set_title(f"{olab}: all three domains vs fewer (M2)", fontsize=9)
            ax2.set_xlabel("M2 contrast, SD units (95% CI)")
            ax2.margins(x=0.12)
    fig.tight_layout()
    if nrow == 2:
        for ax, lab in ((axes[0, 0], "A"), (axes[1, 0], "B")):
            ax.text(-0.42, 1.06, lab, transform=ax.transAxes, fontsize=12, fontweight="bold")
    return _save(fig, outdir, 8)


def fig9_by_system(bc: pd.DataFrame, cfg: Config, outdir: Path) -> Path:
    """System-specific M1 coefficients of the three preparation domains for general
    self-efficacy (top row) and self-efficacy in using digital tools (bottom row); filled markers:
    q < 0.05 within the outcome family."""
    cv = cfg.design["country_var"]
    terms = ["pre_eco", "pre_digital", "pre_content"]
    outs = [("se_z", "general self-efficacy"), ("dse_z", "digital self-efficacy")]
    b = bc[bc["outcome"].isin([o for o, _ in outs]) & bc["term"].isin(terms)].copy()
    b["name"] = b[cv].map(cfg.names())
    order = sorted(b["name"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(11, 2 * (0.3 * len(order) + 1.2)), sharey=True)
    for i, (o, olab) in enumerate(outs):
        for ax, t in zip(axes[i], terms):
            sub = b[(b["term"] == t) & (b["outcome"] == o)].set_index("name").reindex(order)
            y = np.arange(len(order))[::-1]
            col = COLORS[t[4:]]
            ax.errorbar(sub["coef"], y, xerr=1.96 * sub["se"], fmt="none", capsize=2, color=col)
            sig = sub["q_fdr"] < 0.05
            ax.scatter(sub["coef"][sig], y[sig.to_numpy()], s=14, color=col, zorder=3)
            ax.scatter(sub["coef"][~sig], y[~sig.to_numpy()], s=14, facecolor="white", edgecolor=col, zorder=3)
            ax.axvline(0, color="grey", lw=0.8, ls="--")
            ax.set_yticks(y, order, fontsize=7)
            ax.set_title(f"{TERM[t]}: {olab}", fontsize=9)
            if t == "pre_eco":
                ax.text(-0.42, 1.04, "AB"[i], transform=ax.transAxes, fontsize=12, fontweight="bold")
            ax.set_xlabel(f"Coefficient on {olab}, SD (95% CI)")
    fig.tight_layout()
    return _save(fig, outdir, 9)


def fig10_loo(rob: pd.DataFrame, outdir: Path) -> Path:
    r = rob.copy()
    keys = list(dict.fromkeys(zip(r["model"], r["term"])))
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(keys) + 1))
    for i, (m, t) in enumerate(keys):
        sub = r[(r["model"] == m) & (r["term"] == t)]
        loo = sub[sub["spec"].str.startswith("R4")]
        base = sub[sub["spec"].str.startswith("R0")]
        y = len(keys) - 1 - i
        ax.scatter(loo["coef"], [y] * len(loo), color="#9ecae1", s=14, label="leave one system out" if i == 0 else None)
        other = sub[~sub["spec"].str.startswith(("R0", "R4"))]
        ax.scatter(other["coef"], [y] * len(other), marker="x", color="#636363", s=16,
                   label="R1-R3, R5-R8" if i == 0 else None)
        ax.scatter(base["coef"], [y] * len(base), color="#08306b", s=30, zorder=3, label="main" if i == 0 else None)
    ax.axvline(0, color="grey", lw=0.8, ls="--")
    ax.set_yticks(range(len(keys))[::-1], [f"{m}: {t}" for m, t in keys], fontsize=7)
    ax.set_xlabel("Coefficient (SD for self-efficacy, numeracy and digital self-efficacy;\nprobability for training need)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    return _save(fig, outdir, 10)


def run(desc: dict, mod: dict, cfg: Config, outdir: Path, quality: dict | None = None,
        robust: pd.DataFrame | None = None) -> None:
    fig1_workflow(outdir)
    if quality:
        fig2_sample(quality["sample"], cfg, outdir)
        fig3_nonresponse(quality["nonresponse"], cfg, outdir)
    fig4_heatmap(desc["shares"], cfg, outdir)
    fig5_average(desc["shares"], cfg, outdir)
    fig6_profiles(desc["profiles_pre"], cfg, outdir)
    fig7_need_by_pre(desc["need_by_pre"], cfg, outdir)
    fig8_forest(mod["pooled"], outdir, mod.get("contrasts"))
    if "by_country" in mod and len(mod["by_country"]):
        fig9_by_system(mod["by_country"], cfg, outdir)
    if robust is not None:
        fig10_loo(robust, outdir)
