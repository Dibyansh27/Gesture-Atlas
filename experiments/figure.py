"""Render the bundled replay as a timeline for the project README."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

from gesture_atlas.model import ROOT, GestureModel
from gesture_atlas.search import DISPLAY
from gesture_atlas.timeline import demo, events
from gesture_atlas.view import CHAINS


def main():
    rows = demo(GestureModel())
    spans = events(rows)
    examples = [spans[i] for i in (0, 1, 2, 3, 4, 5)]
    bg, fg, mint = "#102027", "#e9f5ef", "#85e7c4"
    fig = plt.figure(figsize=(12, 3.7), facecolor=bg)
    grid = GridSpec(2, 6, figure=fig, height_ratios=[4, 1], left=.055, right=.945,
                    bottom=.15, top=.84, hspace=.65)
    for i, e in enumerate(examples):
        ax = fig.add_subplot(grid[0, i])
        ax.set_facecolor(bg)
        hand = np.asarray(next(s.points for s in rows if s.start == e.start))
        for chain in CHAINS:
            coords = hand[list(chain)]
            ax.plot(*coords.T, color=mint, lw=1.8)
        ax.scatter(*hand.T, color=fg, s=10, zorder=3)
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.axis("off")
        box = grid[0, i].get_position(fig)
        fig.text((box.x0 + box.x1) / 2, .92, DISPLAY[e.label], color=fg, size=11,
                 ha="center", va="center")
    ax = fig.add_subplot(grid[1, :])
    ax.set_facecolor(bg)
    for e in spans:
        ax.barh(0, e.end-e.start, left=e.start, color=mint, edgecolor=bg, height=.75)
        ax.text((e.start+e.end)/2, 0, DISPLAY[e.label], ha="center", va="center", color=bg, size=8)
    ax.set(xlim=(0, rows[-1].end), ylim=(-.5,.5), yticks=[])
    ax.set_xlabel("Replay time (seconds)", color=fg, size=10)
    ax.tick_params(axis="x", colors=fg, labelsize=9, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(ROOT / "artifacts" / "replay-timeline.png", dpi=140, facecolor=bg)
    plt.close(fig)


if __name__ == "__main__":
    main()
