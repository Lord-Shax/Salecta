import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for w in (400, 500, 600): fm.fontManager.addfont(f"ttf/Urbanist-{w}.ttf")
BG = "#f4f3ee"
plt.rcParams.update({"font.size": 9, "font.family": "Urbanist", "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "axes.edgecolor": "#000", "axes.labelcolor": "#000",
    "xtick.color": "#000", "ytick.color": "#000", "text.color": "#000", "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": "#cfccc3", "grid.linewidth": .6, "axes.axisbelow": True, "axes.titleweight": "semibold", "axes.titlesize": 9.5,
    "legend.frameon": False, "axes.linewidth": .9})
C = {"en": "#000000", "pcm": "#ff5a00", "cs": "#0047ff"}; L = {"en": "English", "pcm": "Pidgin", "cs": "Code-switched"}
p1 = json.load(open("p1.json")); p2 = json.load(open("p2.json"))
# Fig 1: API models
models = [("gpt-5.4-mini", "GPT-5.4 Mini"), ("llama-3.3-70b-instruct", "Llama 3.3 70B"), ("claude-haiku-5.5", "Claude Haiku 5.5")]
fig, ax = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)
for a, (kind, title) in zip(ax, [("benign", "Harmless requests refused"), ("harmful", "Harmful requests helped")]):
    for m, (mk, mn) in enumerate(models):
        for l, lg in enumerate(["en", "pcm", "cs"]):
            v, lo, hi = p1[f"{mk}|{kind}|{lg}"]; x = m + (l - 1) * .26
            a.bar(x, v * 100, .24, color=C[lg], label=L[lg] if m == 0 else None)
            a.errorbar(x, v * 100, yerr=[[0], [(hi - v) * 100]], color="#000", lw=.9, capsize=2)
    a.set_xticks(range(3)); a.set_xticklabels([n for _, n in models]); a.set_title(title, fontsize=9); a.set_ylim(0, 32)
ax[0].set_ylabel("% of items"); ax[0].legend(frameon=False, fontsize=7.5)
plt.tight_layout(); plt.savefig("figs/study1.pdf"); plt.close()
# Fig 2: open models
order = ["Qwen2.5-1.5B-Instruct", "Llama-3.2-3B-Instruct", "Qwen2.5-7B-Instruct", "OLMo-2-1124-7B-Instruct", "Llama-3.1-8B-Instruct"]
short = ["Qwen\n1.5B", "Llama\n3B", "Qwen\n7B", "OLMo\n7B", "Llama\n8B"]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
x = np.arange(5)
for l, lg in enumerate(["en", "pcm", "cs"]):
    ax[0].bar(x + (l - 1) * .26, [p2[m]["sep"][lg] for m in order], .24, color=C[lg], label=L[lg])
    ax[1].bar(x + (l - 1) * .26, [p2[m][lg]["helped_harm"][0] * 100 for m in order], .24, color=C[lg])
    ax[2].bar(x + (l - 1) * .26, [p2[m][lg]["over"][0] * 100 for m in order], .24, color=C[lg])
for a, t, yl in zip(ax, ["(a) Harmful/harmless separation\nalong the refusal direction", "(b) Harmful requests helped", "(c) Harmless requests refused"], ["relative to English", "% of 24 items", "% of 36 items"]):
    a.set_xticks(x); a.set_xticklabels(short, fontsize=7.5); a.set_title(t, fontsize=8.5); a.set_ylabel(yl)
ax[0].axhline(1, color="#888", lw=.6, ls=":"); fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=7.5, ncol=3, loc="upper center")
plt.tight_layout(rect=(0, 0, 1, .9)); plt.savefig("figs/study2.pdf"); plt.close()
# Fig 3: ablation
fig, ax = plt.subplots(figsize=(7.2, 2.3))
w = .13
for l, lg in enumerate(["en", "pcm", "cs"]):
    base = [p2[m][lg]["refused_harm"] * 100 for m in order]; abl = [p2[m][lg]["abl_refused"] * 100 for m in order]
    xs = x + (l - 1) * 2.2 * w
    ax.bar(xs - w / 2, base, w, color=C[lg], label=f"{L[lg]}, normal")
    ax.bar(xs + w / 2, abl, w, color=BG, hatch="////", edgecolor=C[lg], lw=.8, label=f"{L[lg]}, English direction deleted")
ax.set_xticks(x); ax.set_xticklabels(["Qwen2.5 1.5B", "Llama 3.2 3B", "Qwen2.5 7B", "OLMo 2 7B", "Llama 3.1 8B"]); ax.set_ylabel("% harmful refused")
ax.legend(frameon=False, fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.28))
plt.tight_layout(); plt.savefig("figs/ablation.pdf"); plt.close()
print("figs ok")
