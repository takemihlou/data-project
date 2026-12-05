"""Plot helpers used by the project notebooks (same idea as plotting.py in the labs)."""
import matplotlib.pyplot as plt

PERIOD_LABELS = {"nov_2019": "Nov. 2019", "feb_2020": "Feb. 2020",
                 "mar_2020_pre": "11-16 Mar. 2020", "lockdown": "Lockdown (17-24 Mar.)"}
PERIOD_COLORS = {"nov_2019": "#1f77b4", "feb_2020": "#2ca02c",
                 "mar_2020_pre": "#ff7f0e", "lockdown": "#d62728"}


def plot_network(roads, values=None, title="", cmap="RdYlGn", vmin=None, vmax=None,
                 legend_label=None, linewidth=0.8):
    """Map of the road network in Lambert-93. Segments with a value (Series indexed by
    link_id) are coloured, the others are drawn in light grey.

    :return: the matplotlib figure
    """
    roads = roads.to_crs(epsg=2154)
    fig, ax = plt.subplots(figsize=(8, 8))
    if values is None:
        roads.plot(ax=ax, color="grey", linewidth=0.5)
    else:
        roads["value"] = roads["link_id"].map(values)
        roads[roads["value"].isna()].plot(ax=ax, color="lightgrey", linewidth=0.3)
        roads[roads["value"].notna()].plot(ax=ax, column="value", cmap=cmap, vmin=vmin, vmax=vmax,
                                           linewidth=linewidth, legend=True,
                                           legend_kwds={"shrink": 0.6, "label": legend_label})
    ax.set_title(title)
    ax.set_axis_off()
    return fig
