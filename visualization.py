import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as PlotPath
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np
import pandas as pd


PALETTE = {
    "Astrocyte": "#4CAEA4",
    "Endothelial": "#4A73A0",
    "Ependymal": "#579B4E",
    "Excitatory neuron": "#D55557",
    "Interneuron": "#8567AB",
    "Microglia": "#89554A",
    "Neural Stem": "#C85C95",
    "Neuroblast": "#9F9FA0",
    "Oligodendrocyte": "#A29D3C",
}
SHORT = {
    "Astrocyte": "Astro", "Endothelial": "Endo", "Excitatory neuron": "ExN",
    "Interneuron": "InterN", "Microglia": "Micro", "Neural Stem": "NSC",
    "Neuroblast": "NB", "Oligodendrocyte": "Oligo", "Ependymal": "Epen",
}
FLOW_SENDERS = [
    "Endothelial", "Excitatory neuron", "Astrocyte", "Interneuron",
    "Oligodendrocyte", "Microglia",
]
FLOW_RECEIVERS = [FLOW_SENDERS[1], FLOW_SENDERS[0], *FLOW_SENDERS[2:]]
LAMININ_PAIRS = (
    ("Lamc1", "Sv2a"), ("Lamb2", "Sv2a"), ("Lamc1", "Dag1"),
    ("Lamb2", "Dag1"), ("Lamc2", "Sv2a"),
)


def _figure(width, height, title):
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 5.2,
        "axes.linewidth": 0.45,
        "axes.edgecolor": "#4c4c4c",
        "xtick.major.width": 0.4,
        "ytick.major.width": 0.4,
        "xtick.labelsize": 5.2,
        "ytick.labelsize": 5.2,
        "legend.fontsize": 6,
        "legend.title_fontsize": 6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "text.usetex": False,
        "savefig.dpi": 600,
    })
    fig = plt.figure(figsize=(width / 72, height / 72), dpi=180)
    fig.suptitle(title, fontsize=8, y=0.98)
    return fig


def _axes(fig, x0, y0, x1, y1):
    """Place axes in points measured from the figure's upper-left corner."""
    width, height = fig.get_size_inches() * 72
    return fig.add_axes((x0 / width, 1 - y1 / height, (x1 - x0) / width, (y1 - y0) / height))


def _text(fig, x, y, text, size, **style):
    width, height = fig.get_size_inches() * 72
    return fig.text(x / width, 1 - y / height, text, fontsize=size,
                    **{"ha": "center", "va": "baseline", **style})


def _spatial_axes(fig, cells, top):
    ax = _axes(fig, 15, top, 193, top + 80)
    x, y = cells["x_plot"], cells["y_plot"]
    ax.set_xlim(x.min() - 85, x.max() + 85)
    ax.set_ylim(y.min() - 85, y.max() + 85)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    return ax


def _colorbar(fig, rect, mappable, ticks, label=None):
    cb = fig.colorbar(mappable, cax=_axes(fig, *rect), ticks=ticks)
    cb.solids.set_rasterized(False)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=1.4, width=0.35, pad=1.1)
    if label:
        cb.set_label(label, fontsize=6, labelpad=3.5)
    return cb


def plot_cell_types(cells):
    fig = _figure(266, 119, "Cell type")
    ax = _spatial_axes(fig, cells, 31)
    for cell_type in cells["cell_type"].value_counts(ascending=True).index:
        group = cells.loc[cells["cell_type"] == cell_type]
        ax.scatter(group["x_plot"], group["y_plot"], s=9,
                   color=PALETTE[cell_type], linewidths=0)
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=3.5,
               markerfacecolor=color, markeredgewidth=0, label=cell_type)
        for cell_type, color in PALETTE.items() if cell_type in set(cells["cell_type"])
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(195 / 266, 1 - 29 / 119),
               handlelength=1, handletextpad=0.65, labelspacing=0.7, borderaxespad=0)
    return fig


def plot_communication_network(events):
    fig = _figure(238, 191, "CCC network")
    types = list(PALETTE)
    counts = pd.crosstab(events["src_cell_type"], events["dst_cell_type"]).reindex(
        index=types, columns=types, fill_value=0,
    )
    pos = np.arange(len(types))
    x0, y0, x1, y1 = 63, 36, 184, 149
    ax = _axes(fig, x0, y0, x1, y1)
    values = counts.to_numpy()
    heat = ax.pcolormesh(np.ma.masked_equal(values, 0), cmap="Reds", vmin=0, vmax=values.max(),
                         edgecolors="none")
    ax.invert_yaxis()
    ax.set_xticks(pos + 0.5, types, rotation=45, ha="right", va="top", rotation_mode="anchor")
    ax.set_yticks(pos + 0.5, types)
    ax.tick_params(length=0, pad=3.6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colors = list(PALETTE.values())
    for index, color in enumerate(colors):
        ax.add_patch(Rectangle((-0.15, index), 0.12, 1, color=color, lw=0, clip_on=False))
        ax.add_patch(Rectangle((index, len(types) + 0.04), 1, 0.13,
                               color=color, lw=0, clip_on=False))
    upper = _axes(fig, x0, 19.6, x1, y0 - 1.2)
    side = _axes(fig, x1 + 1.6, y0, x1 + 16.8, y1)
    receiver_totals, sender_totals = counts.sum(axis=0), counts.sum(axis=1)
    upper.bar(pos + 0.5, receiver_totals, width=0.9, color=colors)
    side.barh(pos + 0.5, sender_totals, height=0.9, color=colors)
    upper.set_xlim(0, len(types))
    side.set_ylim(len(types), 0)
    limit = 1.06 * max(receiver_totals.max(), sender_totals.max())
    totals_ticks = MaxNLocator(nbins=3, steps=[1, 2, 4, 8, 10], integer=True).tick_values(0, limit)
    totals_ticks = totals_ticks[totals_ticks <= limit]
    upper.set_yticks(totals_ticks)
    side.set_xticks(totals_ticks)
    upper.set_ylim(0, limit)
    side.set_xlim(0, limit)
    upper.set_xticks([])
    side.set_yticks([])
    upper.tick_params(length=1.25, pad=0.9)
    side.tick_params(length=1.25, pad=1, labelrotation=90)
    upper.spines[["right", "top", "bottom"]].set_visible(False)
    side.spines[["right", "top", "left"]].set_visible(False)
    _colorbar(fig, (204.5, 64, 208.3, 134), heat, MultipleLocator(200), "Count")
    _text(fig, 12.5, (y0 + y1) / 2, "Sender", 7, rotation=90,
          rotation_mode="anchor", va="center")
    _text(fig, (x0 + x1) / 2, 183, "Receiver", 7)
    return fig


def plot_lr_signaling(events, receivers=("Excitatory neuron", "Endothelial"), top_n=20):
    cross = events.loc[
        events.dst_cell_type.isin(receivers) & events.src_cell_type.ne(events.dst_cell_type)
    ].assign(lr_pair=lambda x: x.ligand + "-" + x.receptor)
    scale = cross.groupby(["src_cell_type", "dst_cell_type", "lr_pair"], as_index=False).confidence.agg(
        count="size", mean_score="mean",
    )
    top = scale.groupby("lr_pair").mean_score.max().sort_values(ascending=False, kind="stable").head(top_n)
    bubbles = scale.loc[scale.lr_pair.isin(top.index)]
    if bubbles.empty:
        raise ValueError("No selected CEs match the receiver cell types.")
    fig = _figure(242, 200, "LR signaling to " + " and ".join(SHORT.get(r, r) for r in receivers))
    ax = _axes(fig, 53, 16, 201, 155.5)
    pairs = sorted(set(zip(bubbles["src_cell_type"], bubbles["dst_cell_type"])),
                   key=lambda pair: (tuple(receivers).index(pair[1]), pair[0]))
    names = [f"{SHORT.get(sender, sender)}→{SHORT.get(receiver, receiver)}" for sender, receiver in pairs]
    lr_order = sorted(bubbles["lr_pair"].unique(), key=str.casefold)
    x = [pairs.index(pair) for pair in zip(bubbles["src_cell_type"], bubbles["dst_cell_type"])]
    y = [lr_order.index(lr) for lr in bubbles["lr_pair"]]
    count_lo, count_hi = scale["count"].agg(["min", "max"])

    def dot_area(counts):
        if count_hi == count_lo:
            return np.full_like(counts, 58.5, dtype=float)
        return 10 + 97 * (counts - count_lo) / (count_hi - count_lo)

    cmap = LinearSegmentedColormap.from_list(
        "lr_score", ["#FFF7EC", "#FDD0A2", "#FDAE6B", "#F16913", "#8C2D04"],
    )
    norm = Normalize(scale["mean_score"].min(), scale["mean_score"].max())
    scatter = ax.scatter(x, y, s=dot_area(bubbles["count"]), c=bubbles["mean_score"],
                         cmap=cmap, norm=norm, linewidths=0, zorder=3)
    ax.set_xlim(-0.5, len(pairs) - 0.5)
    ax.set_ylim(len(lr_order) - 0.5, -0.5)
    ax.set_xticks(range(len(pairs)), names, rotation=45, ha="right", va="top", rotation_mode="anchor")
    ax.set_yticks(range(len(lr_order)), lr_order)
    ax.set_xticks(np.arange(len(pairs) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(lr_order) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="#dedede", linewidth=0.35)
    ax.tick_params(which="major", pad=2, length=1.3)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_color("#bbbbbb")
    cb = _colorbar(fig, (209, 49, 214, 85), scatter, MaxNLocator(nbins=4))
    cb.ax.yaxis.set_major_formatter("{x:.2f}")
    _text(fig, 209, 45.5, "Mean CE score", 6, ha="left")
    max_visible_count = int(bubbles["count"].max())
    step = max(1, (max_visible_count + 4) // 5)
    keys = list(range(step, max_visible_count + 1, step))
    if keys[-1] != max_visible_count:
        keys.append(max_visible_count)
    markers = [
        Line2D([], [], marker="o", linestyle="none", markersize=np.sqrt(dot_area(key)),
               markerfacecolor="#999999", markeredgewidth=0, label=str(key))
        for key in keys
    ]
    fig.legend(handles=markers, title="Count", loc="upper left",
               bbox_to_anchor=(209 / 242, 1 - 95 / 200),
               fontsize=5.2, handletextpad=0.45, labelspacing=0.45, borderaxespad=0)
    _text(fig, 14.5, 86, "LR pair", 7, rotation=90, rotation_mode="anchor", va="center")
    _text(fig, 127, 198, "Sender → receiver", 7)
    return fig


def _node_stack(values, unit, gap):
    nodes, segments = {}, {}
    top = 1.0
    for name, row in values.iterrows():
        node_top = top
        for other, value in row.items():
            if value > 0:
                bottom = top - unit * value
                segments[(name, other)] = (bottom, top)
                top = bottom
        nodes[name] = (top, node_top)
        top -= gap
    return nodes, segments


def plot_communication_flow(events, ligands=("Lamc1", "Lamb2", "Lamc2"), receptors=("Sv2a", "Dag1")):
    flow = events.loc[
        events.ligand.isin(ligands) & events.receptor.isin(receptors)
        & events.src_cell_type.isin(FLOW_SENDERS) & events.dst_cell_type.isin(FLOW_RECEIVERS)
    ]
    counts = pd.crosstab(flow.src_cell_type, flow.dst_cell_type).reindex(
        index=FLOW_SENDERS, columns=FLOW_RECEIVERS, fill_value=0,
    )
    if counts.to_numpy().sum() == 0:
        raise ValueError("No selected CEs match the ligand and receptor groups.")
    weights = counts.pow(0.45)
    fig = _figure(271, 183, "Communication flow")
    ax = _axes(fig, 57, 16.5, 213.5, 178)
    gap = 0.026
    unit = (1 - gap * (len(FLOW_SENDERS) - 1)) / weights.to_numpy().sum()
    left_nodes, left_bands = _node_stack(weights, unit, gap)
    right_nodes, right_bands = _node_stack(weights.T, unit, gap)
    focus = ("Endothelial", "Excitatory neuron")
    for sender, receiver in sorted(left_bands, key=lambda pair: pair == focus):
        bottom0, top0 = left_bands[sender, receiver]
        bottom1, top1 = right_bands[receiver, sender]
        coords = [
            (0.043, top0), (0.35, top0), (0.65, top1), (0.957, top1),
            (0.957, bottom1), (0.65, bottom1), (0.35, bottom0), (0.043, bottom0), (0.043, top0),
        ]
        codes = [PlotPath.MOVETO, *[PlotPath.CURVE4] * 3,
                 PlotPath.LINETO, *[PlotPath.CURVE4] * 3, PlotPath.CLOSEPOLY]
        base = np.array(to_rgb(PALETTE[sender]))
        white_mix = 0.42 if (sender, receiver) == focus else 0.68
        ax.add_patch(PathPatch(PlotPath(coords, codes), lw=0,
                               facecolor=base * (1 - white_mix) + white_mix))
    for nodes, x, text_x, ha in ((left_nodes, 0, -0.019, "right"),
                                 (right_nodes, 0.957, 1.019, "left")):
        for cell_type, (bottom, top) in nodes.items():
            ax.add_patch(Rectangle((x, bottom), 0.043, top - bottom,
                                   color=PALETTE[cell_type], lw=0))
            ax.text(text_x, (bottom + top) / 2, cell_type, ha=ha, va="center")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    return fig


def plot_spatial_communication(cells, events, sender="Endothelial", receiver="Excitatory neuron", lr_pairs=LAMININ_PAIRS):
    pairs = pd.MultiIndex.from_frame(events[["ligand", "receptor"]])
    focal = events.loc[
        events.src_cell_type.eq(sender) & events.dst_cell_type.eq(receiver) & pairs.isin(lr_pairs)
    ]
    if focal.empty:
        raise ValueError("No selected CEs match the cell types and L–R pairs.")
    activity = focal.groupby("dst").confidence.agg(ce_number="size", ce_activity_score="sum")
    cells = cells.join(activity, validate="one_to_one")
    cells[activity.columns] = cells[activity.columns].fillna(0)
    hits = cells.loc[cells.ce_number.gt(0)]
    fig = _figure(248, 115, f"{SHORT.get(sender, sender)} → {SHORT.get(receiver, receiver)} communication")
    ax = _spatial_axes(fig, cells, 15.5)
    ax.scatter(cells["x_plot"], cells["y_plot"], s=3.5, color="#D7DBE2", linewidths=0)
    cmap = LinearSegmentedColormap.from_list(
        "laminin", ["#392449", "#326086", "#20908C", "#5DC963", "#FDE725"],
    )
    score = ax.scatter(hits["x_plot"], hits["y_plot"], s=8.3, c=hits["ce_activity_score"],
                       cmap=cmap, linewidths=0)
    _colorbar(fig, (220, 30.5, 225, 72), score, MultipleLocator(0.4), "Incoming CE score")
    return fig
