"""Axis presentation shared by the scientific Qt charts."""
from matplotlib.ticker import MaxNLocator


def scientific_axes(ax, *, grid=True, ticks=5):
    """Use compact ticks and restrained grid lines without changing plotted values."""
    ax.tick_params(labelsize=9)
    ax.xaxis.label.set_size(10)
    ax.yaxis.label.set_size(10)
    if ax.name == "polar":
        ax.grid(grid, color="#9ba7b5", alpha=.35)
        return
    for label_axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
        if scale == "linear":
            label_axis.set_major_locator(MaxNLocator(ticks))
    for edge in ax.spines.values():
        edge.set_color("#8793a0")
    ax.grid(grid, which="major", color="#9ba7b5", alpha=.28, linewidth=.75)
    ax.set_axisbelow(True)
