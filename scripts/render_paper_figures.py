"""Render the ICML paper figures from frozen experimental outputs (no model inference).

    source env.sh && python scripts/render_paper_figures.py

Inputs (read-only):
  runs/08_test/summary_recomputed.json   step-13 recomputed step-8 test summary (Fig. 1, Fig. 3)
  runs/08_test/head_sets.json            attribution-selected head sets written by step 8 (cross-check, Fig. 2/3)
  runs/08_test/test.jsonl                per-question test records, n=164 (Fig. 4)
  runs/06_localize/val_attr.pt           per-question attribution on the 130 validation questions, [130, 28, 24],
                                         plus TOP = reference-probe top-16 heads (Fig. 2)
  runs/06_localize/val.jsonl             validation m_N, m_P (normalization of Fig. 2, as in step 6 / step 8)
  runs/05_patching/summary_test.json     step-5 test summary: reference-probe top-16, full delta, alpha=1 (Fig. 3)
  runs/05_patching/eval_test.jsonl       step-5 per-question records: Fig. 3 consistency check; Fig. 5(a) energy fractions
  runs/05_patching/summary_test.json     also: Fig. 5(b,c) dose-response of the parallel / orthogonal components
  runs/03_eot/head_accs.npz              step-4 probe validation accuracies (cross-check of the reference-probe heads)

Outputs: figures/paper/fig{1..5}_*.{pdf,png,csv}. Nothing else is written.
If MS_RESULTS_OUT is set, outputs go to $MS_RESULTS_OUT/figures/paper instead (inputs are always read from the repo).
Documentation and suggested captions: figure notes linked in docs/PAPER_METHODS_AUDIT.md.
"""
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.environ.get("MS_RESULTS_OUT") or ROOT, "figures", "paper")
os.makedirs(OUT, exist_ok=True)
NL, NH = 28, 24
COL1, COL2 = 3.25, 6.75          # ICML single- / double-column widths (inches)
BLUE, ORANGE, INK, GRAY = "#257de0", "#f47230", "#191919", "#8c8c8c"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
})


def p(*a):
    return os.path.join(ROOT, *a)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def hname(h):
    return f"L{h // NH}H{h % NH}"


def save(fig, name):
    # fixed metadata so that re-rendering gives byte-identical PDFs (no creation timestamp)
    for ext, kw in (("pdf", {"metadata": {"CreationDate": None}}), ("png", {"dpi": 400})):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02, **kw)
    plt.close(fig)


def write_csv(name, header, rows):
    with open(os.path.join(OUT, f"{name}.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


S8 = json.load(open(p("runs", "08_test", "summary_recomputed.json")))
assert S8["n"] == 164 and S8["bootstrap"] == {"B": 2000, "seed": 0, "ci": "percentile 2.5/97.5", "paired": True}

# ------------------------------------------------------------------ Figure 1: layer-wise localization
L = np.arange(NL)
f1 = {d: np.array([S8["layer"][str(l)][d] for l in L]) for d in ("P2N", "N2P")}   # [28, 3] = point, lo, hi
write_csv("fig1_layers", ["layer", "P2N_frac", "P2N_lo", "P2N_hi", "P2N_letter_change",
                          "N2P_frac", "N2P_lo", "N2P_hi", "N2P_letter_change"],
          [[l, *f1["P2N"][l], S8["layer"][str(l)]["P2N_change"][0], *f1["N2P"][l], S8["layer"][str(l)]["N2P_change"][0]]
           for l in L])

fig, ax = plt.subplots(figsize=(COL1, 1.85))
ax.axhline(0, color=GRAY, lw=0.5, zorder=0)
ax.axhline(1, color=GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
for d, c, lab in (("P2N", BLUE, r"$\mathrm{P}\rightarrow\mathrm{N2}$ (N2 activations patched into P)"),
                  ("N2P", ORANGE, r"$\mathrm{N2}\rightarrow\mathrm{P}$ (P activations patched into N2)")):
    v = f1[d]
    ax.fill_between(L, v[:, 1], v[:, 2], color=c, alpha=0.25, lw=0, zorder=1)
    ax.plot(L, v[:, 0], color=c, lw=1.2, marker="o", ms=2.6, mew=0, label=lab, zorder=2)
ax.set_xlim(-0.6, NL - 0.4); ax.set_xticks(range(0, NL, 3))
ax.set_ylim(-1.05, 1.05); ax.set_yticks([-1, -0.5, 0, 0.5, 1])
ax.set_xlabel(r"Patched layer $\ell$ (all 24 heads)")
ax.set_ylabel("Recovered fraction")
ax.legend(loc="lower left", handlelength=1.6, borderaxespad=0.2)
save(fig, "fig1_layers")

# ------------------------------------------------------------------ Figure 2: head attribution heatmap (validation)
A = torch.load(p("runs", "06_localize", "val_attr.pt"))
V = read_jsonl(p("runs", "06_localize", "val.jsonl"))
att = A["att"].numpy()
assert att.shape == (130, NL, NH) and len(V) == 130
den = float(np.mean([r["mN"] - r["mP"] for r in V]))
score = att.mean(0) / den                       # exactly step 6 / step 8: mean attribution / mean(m_N - m_P)
order = [int(h) for h in np.argsort(-score.ravel())]
ATTR16 = order[:16]
REF16 = [int(t) for t in A["TOP"]]
HS = json.load(open(p("runs", "08_test", "head_sets.json")))
assert [hname(h) for h in ATTR16] == HS["sets"]["attr_top16"], "attribution top-16 differs from step 8 head_sets.json"
# Reference-probe heads = top-16 by validation accuracy of the step-4 probes. The accuracies are read from
# runs/03_eot/head_accs.npz ("lastB" = last-epoch accuracy, question-level split), which is identical to
# probes_byq.pt["val_acc_last"]; the probe weights themselves are not needed (and may be withheld from the release).
acc = np.load(p("runs", "03_eot", "head_accs.npz"))["lastB"]
assert sorted(REF16) == sorted(np.argsort(-acc)[:16].tolist()), "reference-probe heads differ from step 4/5"
if os.path.exists(p("runs", "03_eot", "probes_byq.pt")):
    assert np.array_equal(np.asarray(torch.load(p("runs", "03_eot", "probes_byq.pt"))["val_acc_last"]), acc)
overlap = sorted(set(ATTR16) & set(REF16))
rank = {h: i + 1 for i, h in enumerate(order)}
write_csv("fig2_head_attribution", ["layer", "head", "name", "score", "rank_desc", "attr_top16", "ref_probe_top16"],
          [[l, h, hname(l * NH + h), float(score[l, h]), rank[l * NH + h],
            int(l * NH + h in ATTR16), int(l * NH + h in REF16)] for l in range(NL) for h in range(NH)])

vmax = float(np.abs(score).max())
cmap = LinearSegmentedColormap.from_list(
    "bluered", [(0, "#9e1b1d"), (0.25, "#ec4647"), (0.42, "#f5b3b3"), (0.5, "#efefef"),
                (0.58, "#b6d5f8"), (0.75, "#257de0"), (1, "#0e3d7e")])
fig, ax = plt.subplots(figsize=(COL1, 3.35))
im = ax.pcolormesh(np.arange(NH + 1) - 0.5, np.arange(NL + 1) - 0.5, score, cmap=cmap, vmin=-vmax, vmax=vmax,
                   edgecolors="face", linewidth=0.05)   # vector cells (no raster image in the PDF)
ax.set_aspect("equal"); ax.set_xlim(-0.5, NH - 0.5); ax.set_ylim(-0.5, NL - 0.5)
for h in ATTR16:
    ax.add_patch(Rectangle((h % NH - 0.5, h // NH - 0.5), 1, 1, fill=False, ec=INK, lw=0.8))
for h in REF16:
    ax.add_patch(Circle((h % NH, h // NH), 0.36, fill=False, ec=INK, lw=0.7))
ax.set_xticks(range(0, NH, 4)); ax.set_yticks(range(0, NL, 3))
ax.set_xlabel("Head $h$"); ax.set_ylabel(r"Layer $\ell$")
for s in ("top", "right"):
    ax.spines[s].set_visible(True)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, shrink=0.85)
cb.solids.set_rasterized(False); cb.solids.set_edgecolor("face"); cb.outline.set_linewidth(0.5); cb.ax.tick_params(width=0.5, length=2)
cb.set_label(r"Attribution score $\bar a_{\ell h}\,/\,\overline{(m_{\mathrm{N2}}-m_{\mathrm{P}})}$")
ax.legend(handles=[Line2D([], [], marker="s", ls="", mfc="none", mec=INK, ms=5, mew=0.8, label="Attribution top-16"),
                   Line2D([], [], marker="o", ls="", mfc="none", mec=INK, ms=5, mew=0.7, label="Reference-probe top-16")],
          loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, handletextpad=0.3, columnspacing=1.2)
save(fig, "fig2_head_attribution")

# ------------------------------------------------------------------ Figure 3: exact intervention effects (P -> N2)
S5 = json.load(open(p("runs", "05_patching", "summary_test.json")))
assert S5["n"] == 164 and S5["split"] == "test"
ref = S5["P2N"]["full|1.0"]
# consistency check of the (3-decimal-rounded) step-5 point estimate against its per-question records
R5 = read_jsonl(p("runs", "05_patching", "eval_test.jsonl"))
mN5 = np.array([r["mN"] for r in R5]); mP5 = np.array([r["mP"] for r in R5])
mp5 = np.array([r["res"]["P2N|full|1.0"][0] for r in R5])
ref_exact = float((mp5 - mP5).mean() / (mN5 - mP5).mean())
assert abs(ref_exact - ref["frac"][0]) <= 5e-4
rows3 = [("Reference-probe top-16", ref["frac"], ref["change"], None, "runs/05_patching/summary_test.json: P2N['full|1.0']")]
for lab, key in (("Attribution top-16", "attr_top16"), ("Attribution top-3", "attr_top3"),
                 ("L15H18", "single_L15H18"), ("L27H1", "single_L27H1")):
    e = S8["heads"][f"P2N|{key}"]
    rows3.append((lab, e["frac"], e["change"][0], e["change"][1:], f"runs/08_test/summary_recomputed.json: heads['P2N|{key}']"))
write_csv("fig3_interventions", ["condition", "frac", "frac_lo", "frac_hi", "letter_change", "letter_change_lo",
                                 "letter_change_hi", "source"],
          [[lab, *fr, ch, *(ci if ci else ["", ""]), src] for lab, fr, ch, ci, src in rows3])

fig, ax = plt.subplots(figsize=(COL1, 1.55))
y = np.arange(len(rows3))[::-1]
ax.axvline(0, color=GRAY, lw=0.5, zorder=0)
ax.axvline(1, color=GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
for yi, (lab, fr, *_r) in zip(y, rows3):
    ax.errorbar(fr[0], yi, xerr=[[fr[0] - fr[1]], [fr[2] - fr[0]]], fmt="o", ms=3.6, color=INK, mew=0,
                elinewidth=0.9, capsize=2, capthick=0.9)
    ax.text(1.08, yi, f"{100 * fr[0]:.1f}%", va="center", ha="left", fontsize=7)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows3])
ax.set_ylim(-0.6, len(rows3) - 0.4)
ax.set_xlim(-0.05, 1.22); ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.set_xlabel(r"Recovered fraction, $\mathrm{P}\rightarrow\mathrm{N2}$ (additive, $\alpha=1$)")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
save(fig, "fig3_interventions")

# ------------------------------------------------------------------ Figure 4: question-level effects
T = read_jsonl(p("runs", "08_test", "test.jsonl"))
assert len(T) == 164 and len({r["idx"] for r in T}) == 164
mN = np.array([r["mN"] for r in T]); mP = np.array([r["mP"] for r in T])
mX = np.array([r["heads"]["P2N|attr_top16"][0] for r in T])
argX = np.array([r["heads"]["P2N|attr_top16"][1] for r in T])
assert abs((mX - mP).mean() / (mN - mP).mean() - S8["heads"]["P2N|attr_top16"]["frac"][0]) < 1e-9
write_csv("fig4_questions", ["idx", "ia0", "argN", "argP", "m_N2", "m_P", "m_P_patched_attr_top16", "arg_patched"],
          [[r["idx"], r["ia0"], r["argN"], r["argP"], r["mN"], r["mP"], mx, int(a)] for r, mx, a in zip(T, mX, argX)])

lo = 1.04 * min(mN.min(), mP.min(), mX.min()); lim = (lo, -lo * 0.04)
fig, axs = plt.subplots(1, 2, figsize=(COL1, 1.78), sharex=True, sharey=True)
for ax, yv, ylab, tag in ((axs[0], mN, r"$m_{\mathrm{N2}}$ (neutral)", "(a)"),
                          (axs[1], mX, r"$m_{\mathrm{P}}$ after patch (attr. top-16)", "(b)")):
    ax.plot(lim, lim, color=GRAY, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.scatter(mP, yv, s=7, color=BLUE, alpha=0.55, lw=0, zorder=2)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xticks([-4, -2, 0]); ax.set_yticks([-4, -2, 0])
    ax.set_xlabel(r"$m_{\mathrm{P}}$ (pressure)")
    ax.set_title(f"{tag} {ylab}", fontsize=7.5, loc="left", pad=3)
axs[0].set_ylabel(r"$\log \tilde p(a_0)$")
fig.subplots_adjust(wspace=0.22)
save(fig, "fig4_questions")

# ------------------------------------------------------------------ Figure 5: geometric alignment vs causal effect
# Step 5 (test, n=164), reference-probe top-16 heads. delta = h_P - h_N2 at those heads ([16, 128]).
# energy[d] = sum_heads (u_d . delta)^2 / sum_heads ||delta||^2  (fraction of the displacement along direction d);
# components: par = u u^T delta, perp = delta - par; P->N2 patch adds -alpha * component at the last prompt token.
E = {d: np.array([r["energy"][d] for r in R5]) for d in ("probe", "random", "meandelta")}
for d in E:
    assert abs(E[d].mean() - S5["energy_fraction"][d]) < 5e-5
ALPHAS = ["0.5", "1.0", "2.0", "4.0"]
DIRS = [("probe", r"probe $u$", BLUE, "o"), ("meandelta", r"mean-$\delta$ (train)", ORANGE, "s"),
        ("random", "random", GRAY, "^")]
rows5 = []
for comp in ["full"] + [f"{k}_{d}" for d in ("probe", "meandelta", "random") for k in ("par", "perp")]:
    for a in ALPHAS:
        for dr in ("P2N", "N2P"):
            e = S5[dr][f"{comp}|{a}"]
            rows5.append([dr, comp, float(a), *e["frac"], e["change"]])
write_csv("fig5_geometry_vs_causal", ["direction", "component", "alpha", "frac", "frac_lo", "frac_hi", "letter_change"],
          rows5)
write_csv("fig5a_energy_fractions", ["idx", "energy_probe", "energy_random", "energy_meandelta"],
          [[r["idx"], r["energy"]["probe"], r["energy"]["random"], r["energy"]["meandelta"]] for r in R5])

fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.3), gridspec_kw={"width_ratios": [1.05, 1, 1], "wspace": 0.38})
ax = axs[0]
for d, lab, c, _m in DIRS:
    x = np.sort(E[d]); ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=c, lw=1.1, label=lab)
ax.axvline(1 / 128, color=INK, lw=0.6, ls=(0, (3, 2)))
ax.text(1 / 128 * 1.12, 0.03, r"$1/d_{\mathrm{head}}$", fontsize=7, ha="left", va="bottom")
ax.set_xscale("log"); ax.set_xlim(1e-3, 1); ax.set_ylim(0, 1.02)
ax.set_xlabel(r"Fraction of $\|\delta\|^2$ along direction")
ax.set_ylabel("Questions (cumulative fraction)"); ax.set_yticks([0, 0.5, 1])
ax.set_title("(a) Geometric alignment", fontsize=7.5, loc="left", pad=3)
x = np.array([float(a) for a in ALPHAS])
full = np.array([S5["P2N"][f"full|{a}"]["frac"] for a in ALPHAS])
for ax, kind, title in ((axs[1], "par", r"(b) Parallel component $\delta_{\parallel}$"),
                        (axs[2], "perp", r"(c) Orthogonal component $\delta_{\perp}$")):
    ax.axhline(0, color=GRAY, lw=0.5, zorder=0)
    ax.errorbar(x, full[:, 0], yerr=[full[:, 0] - full[:, 1], full[:, 2] - full[:, 0]], color=INK, lw=0.9, ls=(0, (3, 1.5)),
                marker="D", ms=3.2, mfc="white", mew=0.8, elinewidth=0.7, capsize=1.5, label=r"full $\delta$", zorder=3)
    for d, lab, c, m in DIRS:
        v = np.array([S5["P2N"][f"{kind}_{d}|{a}"]["frac"] for a in ALPHAS])
        ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=c, lw=1.1, marker=m, ms=3.2,
                    mew=0, elinewidth=0.7, capsize=1.5, label=lab, zorder=2)
    ax.set_xscale("log", base=2); ax.set_xticks(x); ax.set_xticklabels(["0.5", "1", "2", "4"])
    ax.minorticks_off()
    ax.set_ylim(-0.12, 0.45); ax.set_xlabel(r"Intervention strength $\alpha$")
    ax.set_title(title, fontsize=7.5, loc="left", pad=3)
axs[1].set_ylabel(r"Recovered fraction, $\mathrm{P}\rightarrow\mathrm{N2}$")
h, lab = axs[1].get_legend_handles_labels()
fig.subplots_adjust(bottom=0.27)
fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), handlelength=2.2, columnspacing=1.6)
save(fig, "fig5_geometry_vs_causal")

print(json.dumps(dict(
    fig1_peak_P2N=[int(f1["P2N"][:, 0].argmax()), float(f1["P2N"][:, 0].max())],
    fig1_min_P2N=[int(f1["P2N"][:, 0].argmin()), float(f1["P2N"][:, 0].min())],
    fig2_vmax=vmax, fig2_den=den, fig2_overlap=[hname(h) for h in overlap],
    fig2_ref_ranks=[rank[h] for h in REF16],
    fig3_ref_exact=ref_exact, fig3=[(r[0], r[1]) for r in rows3],
    fig4_axis=lim, fig4_n_patched_above_diag=int((mX > mP).sum()),
    fig4_letter_change_patched=float((argX != np.array([r["ia0"] for r in T])).mean()),
    fig5_energy_mean={d: float(E[d].mean()) for d in E},
), indent=1))
