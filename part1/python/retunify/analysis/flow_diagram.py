"""Figure 1: participant flow (CONSORT-style) for the crossover study."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fig, ax = plt.subplots(figsize=(7.2, 6.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off"); fig.patch.set_facecolor("white")
def box(x, y, w, h, text, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec="#333333", lw=1.1))
    ax.text(x, y, text, ha="center", va="center", fontsize=8.6, family="DejaVu Sans", fontweight="bold" if bold else "normal", linespacing=1.4)
def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.1))
box(5, 9.3, 5.2, 0.9, "Assessed for eligibility and enrolled\n(n = 50; grades 9–12, ages 14–17)", True)
box(5, 7.9, 6.2, 1.0, "Baseline measures recorded (heart rate, respiratory rate,\nemotional rating); counterbalanced order assigned")
arrow(5, 8.85, 5, 8.4)
arrow(5, 7.4, 2.6, 6.55); arrow(5, 7.4, 7.4, 6.55)
box(2.6, 6.0, 4.2, 1.0, "Session 1: A4 = 432 Hz first\n(n = 26)", True); box(7.4, 6.0, 4.2, 1.0, "Session 1: A4 = 440 Hz first\n(n = 24)", True)
box(2.6, 4.55, 4.2, 1.3, "3-min blinded listening, ~65 dB SPL\nPost-listening measures\nMemory battery (recall + recognition)"); box(7.4, 4.55, 4.2, 1.3, "3-min blinded listening, ~65 dB SPL\nPost-listening measures\nMemory battery (recall + recognition)")
arrow(2.6, 5.5, 2.6, 5.2); arrow(7.4, 5.5, 7.4, 5.2)
box(5, 3.15, 3.6, 0.7, "Washout; crossover to the other tuning")
arrow(2.6, 3.9, 4.0, 3.5); arrow(7.4, 3.9, 6.0, 3.5)
box(2.6, 1.85, 4.2, 0.9, "Session 2: A4 = 440 Hz\n(n = 26)", True); box(7.4, 1.85, 4.2, 0.9, "Session 2: A4 = 432 Hz\n(n = 24)", True)
arrow(4.0, 2.8, 2.9, 2.3); arrow(6.0, 2.8, 7.1, 2.3)
box(5, 0.5, 6.4, 0.8, "Analyzed: 50 participants with both conditions (0 withdrawals, 0 missing outcomes)", True)
arrow(2.6, 1.4, 4.2, 0.9); arrow(7.4, 1.4, 5.8, 0.9)
fig.savefig(f"{ROOT}/figures_journal/fig0_flow_diagram.png", dpi=200, bbox_inches="tight", facecolor="white"); print("flow ok")
