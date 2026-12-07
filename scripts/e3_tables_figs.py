"""Regenerates the table rows (LaTeX) and the figures from results/.
Run from the repository root:  python scripts/e3_tables_figs.py  -> prints table rows, writes figures/Fig_E3_Protocols.png and figures/Fig_Power_Resources.png."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from math import sqrt
D = "results/"
TASKS = ["CN_vs_AD", "CN_vs_MCI", "MCI_vs_AD"]; TN = {t: t.replace("_", " ") for t in TASKS}
def wil(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z*sqrt(p*(1-p)/n + z*z/(4*n*n)) / d; return 100*(c-h), 100*(c+h)
r = json.load(open(D + "results.json"))
print("% ---- tab:overlap")
a = pd.read_csv(D + "audit_image_level_split.csv"); a = a[a.order == "listdir"].set_index("task")
s = pd.read_csv(D + "supplied_checkpoints_eval.csv"); s = s[s.order == "listdir"]
for t in TASKS:
    x = a.loc[t]; print(f"{TN[t]} & {x.n_train} / {x.n_val} & {x.subjects_train} / {x.subjects_val} & {x.subjects_in_both} & {x.val_images_subject_in_train} of {x.n_val} ({100*x.frac_val_images_subject_in_train:.1f}\\%) \\\\")
print("% ---- tab:earlier")
for t in TASKS:
    for m, lab in (("FP32", "FP32"), ("INT4 (15 niveaux)", "INT4")):
        v = s[(s.task == t) & (s.model == m) & (s.subset == "validation complète")].iloc[0]; tr = s[(s.task == t) & (s.model == m) & (s.subset == "entraînement")].iloc[0]
        lo, hi = wil(v.TP + v.TN, v.n)
        print(f"{TN[t]} & {lab} & {100*tr.acc:.1f} & {v.TN}/{v.FP}/{v.FN}/{v.TP} & {100*v.acc:.1f} [{lo:.1f}, {hi:.1f}] & {100*v.sens:.1f} & {100*v.spec:.1f} & {100*v.bal_acc:.1f} \\\\")
print("% ---- tab:matched")
m = pd.read_csv(D + "matched_protocol_summary.csv"); ARMS = ["FP32", "PTQ", "FP32-FT", "QAT", "FP32-IMG"]
for t in TASKS:
    for arm in ARMS:
        x = m[(m.task == t) & (m.arm == arm)].iloc[0]
        print(f"{TN[t] if arm == 'FP32' else ''} & {arm} & {100*x.acc:.1f} & {100*x.sens:.1f} & {100*x.spec:.1f} & {100*x.bal_acc:.1f} [{100*x.bal_lo:.1f}, {100*x.bal_hi:.1f}] & {x.auc:.3f} \\\\")
    print("\\addlinespace[3pt]")
print("% ---- tab:paired")
p = pd.read_csv(D + "matched_protocol_paired_tests.csv")
for t in TASKS:
    for ref, cmp_ in (("FP32-FT", "QAT"), ("FP32", "PTQ")):
        x = p[(p.task == t) & (p.reference == ref) & (p.compared == cmp_)].iloc[0]
        print(f"{TN[t] if ref == 'FP32-FT' else ''} & {cmp_} vs {ref} & ${100*x.delta_bal:+.1f}$ [${100*x.delta_bal_lo:+.1f}$, ${100*x.delta_bal_hi:+.1f}$] & {x.only_compared_correct} / {x.only_reference_correct} & {x.mcnemar_exact_p:.3f} & {100*x.label_agreement:.1f} \\\\")
print("% ---- tab:vote")
for v in r["three_expert_vote"]:
    if v["arm"] not in ("FP32", "QAT"): continue
    for c in ("CN", "MCI", "AD"):
        d = v["per_class"][c]
        print(f"{v['arm'] if c == 'CN' else ''} & {c} ({d['n']}) & {100*d['p_expert1']:.1f}, {100*d['p_expert2']:.1f} & [{100*d['frechet_lo']:.1f}, {100*d['frechet_hi']:.1f}] & {100*d['independence']:.1f} & {100*d['recall']:.1f} & {100*d['review']:.1f} \\\\")
    print(f" & All ({v['n']}) & --- & [{100*v['frechet_lo']:.1f}, {100*v['frechet_hi']:.1f}] & {100*v['independence']:.1f} & {100*v['accuracy_3class']:.1f} & {100*v['review_rate']:.1f} \\\\")
    print("\\addlinespace[3pt]")
print("% ---- tab:ladder")
l = pd.read_csv(D + "integer_model_ladder.csv"); models = list(l.model.unique())
names = [("reference_int", "Integer reference (8-bit input, biases, ReLU)"), ("no_relu_f6", "No ReLU after the 84-neuron layer"), ("no_relu_conv", "No ReLU after the convolutions"),
         ("no_bias", "No biases"), ("in_1bit_msb", "1-bit input, most significant bit"), ("in_1bit_lsb", "1-bit input, least significant bit"), ("rtl_datapath", "All RTL simplifications together")]
for k, lab in names:
    row = lab
    for mod in models:
        for t in TASKS:
            x = l[(l.model == mod) & (l.task == t) & (l.variant == k)].iloc[0]; row += f" & {100*x.agreement_with_float:.1f}"
    print(row + " \\\\")
print("% ---- widths (max over folds and tasks)")
for mod in models:
    for k in ("reference_int", "rtl_datapath"):
        x = l[(l.model == mod) & (l.variant == k)][[c for c in l.columns if c.startswith("bits_")]].max(); print("%", mod, k, x.astype(int).tolist())
print("%", r["integer_model_worst_case_bits"])
# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8}); BLUE, RED = "#1f4e9e", "#b04040"
pf = pd.read_csv(D + "matched_protocol_per_fold.csv")
fig, axs = plt.subplots(1, 3, figsize=(10.2, 3.0), sharey=True)
for ax, t in zip(axs, TASKS):
    for j, arm in enumerate(ARMS):
        x = m[(m.task == t) & (m.arm == arm)].iloc[0]; b = 100 * x.bal_acc
        ax.bar(j, b, 0.7, color=RED if arm == "FP32-IMG" else BLUE)
        ax.errorbar(j, b, yerr=[[b - 100*x.bal_lo], [100*x.bal_hi - b]], fmt="none", ecolor="k", capsize=2.5, lw=0.9)
        v = pf[(pf.task == t) & (pf.arm == arm)].bal_acc.values * 100
        ax.scatter(j + np.linspace(-0.2, 0.2, len(v)), v, s=7, color="white", edgecolor="k", linewidth=0.5, zorder=3)
        ax.text(j, 2, f"{b:.1f}", ha="center", va="bottom", color="white", fontsize=7)
    ax.axhline(50, color="k", ls=":", lw=0.7); ax.set_xticks(range(len(ARMS))); ax.set_xticklabels(ARMS, fontsize=7); ax.set_title(TN[t], fontsize=8.5); ax.set_ylim(0, 100); ax.grid(axis="y", lw=0.3)
axs[0].set_ylabel("Balanced accuracy (%)")
plt.tight_layout(); plt.savefig("figures/Fig_E3_Protocols.png", dpi=300); plt.close()
cfg = ["fpga_a\n(PS only)", "lstm_seq", "lstm_par", "fpga_b", "fpga_d", "fpga_e"]; pw = [1.526, 1.691, 1.684, 1.712, 1.709, 1.744]
fig, axs = plt.subplots(1, 2, figsize=(8.2, 2.9))
ax = axs[0]; ax.bar(range(6), pw, color=["#888"] + [BLUE] * 5)
for i, v in enumerate(pw): ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=6.5)
ax.set_xticks(range(6)); ax.set_xticklabels(cfg, fontsize=6.5); ax.set_ylim(0, 2.1); ax.set_ylabel("Vivado-estimated on-chip power (W)"); ax.set_title("(a) E2 configurations, XC7Z020 (estimates, zero baseline)", fontsize=8)
ax = axs[1]; names2 = ["E1\nXC7Z010", "E2 fpga_e\nXC7Z020", "E3 prototype\nXC7Z010"]; val = [55.9, 44.1, 64.9]
ax.bar(range(3), val, color=[RED, BLUE, "#5a9e5a"])
for i, v in enumerate(val): ax.text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=6.5)
ax.set_xticks(range(3)); ax.set_xticklabels(names2, fontsize=7); ax.set_ylim(0, 80); ax.set_ylabel("LUT utilisation (%) of each device"); ax.set_title("(b) Logic footprint (devices differ)", fontsize=8)
plt.tight_layout(); plt.savefig("figures/Fig_Power_Resources.png", dpi=300); plt.close()
