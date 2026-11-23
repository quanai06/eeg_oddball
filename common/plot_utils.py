"""Ham ve dung chung cho cac script giai thich (topomap, style)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne

from common import config

INK, MUTED, GRID, BLUE, ORANGE, GRAY = "#0b0b0b", "#52514e", "#e6e5df", "#2a78d6", "#eb6834", "#8a897f"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b5b4ac")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def make_info(ch_names):
    info = mne.create_info(list(ch_names), config.SFREQ_OUT, "eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="ignore")
    return info


def topo(ax, values, info, vlim=None, cmap="RdBu_r"):
    vlim = vlim or (-abs(values).max(), abs(values).max())
    return mne.viz.plot_topomap(values, info, axes=ax, show=False, vlim=vlim, cmap=cmap, contours=0)[0]
