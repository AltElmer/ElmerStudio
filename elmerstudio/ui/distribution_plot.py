"""Responsive dose-distribution figures sharing the same scientific data contract."""
from textwrap import fill

from matplotlib.ticker import MaxNLocator, ScalarFormatter

from ..core.dose import distribution_notice
from .scientific_plot import scientific_axes


def show_distributions(plot, datasets, *, title=""):
    """Draw paired density/ECDF panels and reflow the existing artists on resize."""
    fig, canvas = plot.fig, plot.canvas
    if connection := getattr(plot, "_distribution_resize", None):
        canvas.mpl_disconnect(connection)
    fig.clear()
    if title:
        fig.suptitle(title)
    options = list(datasets)
    if not any(stats["population_weight"] for _, stats in options):
        notice = distribution_notice(options[0][1])
        message = fig.text(.5, .49, "", ha="center", va="center")

        def reflow(_=None):
            if message not in fig.texts:
                return
            message.set_text(fill(notice, width=max(23, min(75, canvas.width()//8))))
            canvas.draw_idle()
    else:
        grid_axes = []
        for label, stats in options:
            density, cdf = [fig.add_subplot(grid) for grid in fig.add_gridspec(1, 2)]
            grid_axes.extend((density, cdf))
            unit = stats["unit"]
            x, y = stats["ecdf_dose"], stats["ecdf"]
            point_mass = len(x) == 1
            if stats["bin_edges"]:
                if point_mass:
                    density.stem(x, y, basefmt=" ")
                    density.set(ylim=(0, 1.02))
                else:
                    density.stairs(stats["pdf"], stats["bin_edges"])
                cdf.step([x[0], *x], [0, *y], where="post")
                cdf.scatter(x[-1:], y[-1:], s=10)
            if notice := distribution_notice(stats):
                density.text(.5, .5, fill(notice, 31), ha="center", va="center", transform=density.transAxes)
            density.set_ylabel("Point mass fraction" if point_mass else f"Density (1/({unit}))")
            cdf.set(ylabel="Cumulative fraction", ylim=(0, 1.02))
            for ax in (density, cdf):
                if label:
                    ax.set_title(label, loc="left", fontsize="small")

        def reflow(_=None):
            if not all(ax in fig.axes for ax in grid_axes):
                return
            width, height = canvas.width(), canvas.height()
            cols = 2 if width >= 580 else 1
            rows = len(grid_axes)//cols
            layout = fig.add_gridspec(rows, cols,
                                     left=min(.28, max(.10, 86/max(width, 1))),
                                     right=.96, bottom=min(.28, max(.10, 57/max(height, 1))),
                                     top=.89 if title else .94, wspace=.42, hspace=.83 if rows > 1 else .25)
            for i, ax in enumerate(grid_axes):
                ax.set_subplotspec(layout[i])
                _, stats = options[i//2]
                unit = stats["unit"].replace("^2", "²").replace("^3", "³")
                label = f"{stats['quantity']} ({unit})"
                ax.set_xlabel(fill(label, 35 if cols == 2 else 48), fontsize="small")
                scientific_axes(ax, ticks=4)
                ax.xaxis.set_major_locator(MaxNLocator(4))
                ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
                ax.yaxis.set_major_locator(MaxNLocator(3, prune="upper") if i % 2 else MaxNLocator(3))
                ax.tick_params(labelsize="small")
            canvas.draw_idle()

    plot._distribution_resize = canvas.mpl_connect("resize_event", reflow)
    reflow()
