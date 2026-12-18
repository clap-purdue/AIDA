import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import pandas as pd

XLSX_PATH = "counts.xlsx"
LABEL_MAP = {
    # "SP": "spelling", "WC": "word choice", ...
}

df = pd.read_excel(XLSX_PATH)
df = df.sort_values("Count", ascending=False).reset_index(drop=True)

labels = [LABEL_MAP.get(t, t) for t in df["Error"]]
counts = df["Count"].tolist()

targets = {"spelling", "article", "preposition", "verb tense", "agreement", "plural"}

TEAL      = "#1F9E8F"
TEAL_DARK = "#137066"
GREY_BAR  = "#D2DADD"
GREY_TXT  = "#8A9296"
INK       = "#22333B"

n = len(labels)
y = list(range(n))[::-1]  # largest at top

max_c = max(counts) if counts else 0

def kfmt(v):
    """Compact number label: 1_250_000 -> '1.2M', 5_465 -> '5K', 800 -> '800'."""
    if v >= 1_000_000:
        return f"{v/1_000_000:.1f}M"
    if v >= 1_000:
        return f"{v/1_000:.0f}K"
    return f"{int(v)}"


plt.rcParams.update({"font.family": "Sans", "font.size": 12, "axes.edgecolor": "#B8C0C4",})

fig, ax = plt.subplots(figsize=(8.2, 9.2))

bar_colors = [TEAL if lab in targets else GREY_BAR for lab in labels]
edge_colors = [TEAL_DARK if lab in targets else "#C2CBCE" for lab in labels]

bars = ax.barh(y, counts, color=bar_colors, edgecolor=edge_colors, linewidth=0.8, height=0.82, zorder=3)

offset = max_c * 0.012
for yi, c, lab in zip(y, counts, labels):
    is_t = lab in targets
    ax.text(c + offset, yi, kfmt(c), va="center", ha="left",
            fontsize=10.5, color=(TEAL_DARK if is_t else GREY_TXT),
            fontweight=("bold" if is_t else "normal"), zorder=4)

ax.set_yticks(y)
ax.set_yticklabels(labels)
for tick, lab in zip(ax.get_yticklabels(), labels):
    if lab in targets:
        tick.set_color(TEAL_DARK)
        tick.set_fontweight("bold")
    else:
        tick.set_color(GREY_TXT)

ax.set_xlim(0, max_c * 1.08)
ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v/1000)}K"))
ax.tick_params(axis="x", labelcolor=INK, labelsize=11)
ax.set_xlabel("Occurrences in EFCAMDAT error-coded subcorpus", fontsize=12.5, color=INK, labelpad=8)

ax.xaxis.grid(True, color="#E4E9EB", linewidth=1, zorder=0)
ax.set_axisbelow(True)

for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#B8C0C4")
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", color="#B8C0C4")

# legend
legend = ax.legend(
    handles=[
        Patch(facecolor=TEAL, edgecolor=TEAL_DARK, label="AIDA target (current release)"),
        Patch(facecolor=GREY_BAR, edgecolor="#C2CBCE", label="other error category"),
    ],
    loc="lower right", frameon=False, fontsize=11.5,
    handlelength=1.3, handleheight=1.3, borderpad=0.8,
)

fig.tight_layout()
fig.savefig("fig3.pdf", bbox_inches="tight")
print("saved")