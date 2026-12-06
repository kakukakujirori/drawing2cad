#!/usr/bin/env python3
"""Stage C: simultaneous green frequency / purple tool outlines.

Consumes fixed Episode/Move assignments. Counting and plotting are mechanical;
no source-text classification, LLM calls, or logged CAD code execution.
Standalone restoration (2026-10-30): aggregation is included below because the
original plot_stage_c.py dependency was not attached. The default --only paper
produces the four manuscript-referenced figures. --only all also renders both
original Behavior overview figures. --layout review retains the original
Purpose review layout. P2/P3 defaults to one horizontal row with cell values
and separators inside the heatmaps only. Fixed assignments are never modified.
Paper Purpose headings include each model's mean mesh IoU (aggregate_run's mean row),
kept in data/observation_mesh_iou.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextPath
from matplotlib.transforms import ScaledTranslation

ROOT = Path(__file__).resolve().parent
MODELS = [
    "native_astra_6.0",
    "native_sol_6.0",
    "native_luna_6.0",
    "native_opus_5.5",
    "native_sonnet_5.5",
]
NAMES = ["Astra", "Sol", "Luna", "Opus", "Sonnet"]
# Figure-only abbreviations. The frozen codebook and category boundaries do not change.
PAPER_PURPOSE_NAMES = {
    "P_ACCESS": "Drawing access",
    "P_INTERPRET": "Drawing interpretation",
    "P_QUANTIFY": "Geometric values",
    "P_PLAN": "Construction plan",
    "P_BUILD": "Model construction",
    "P_CHECK": "Model assessment",
    "P_REVISE": "Model revision",
    "P_VIEW": "View preparation",
    "P_WORKFLOW": "Workflow support",
    "P_DELIVER": "Delivery",
}
GREEN = ListedColormap(
    ["#f5f6f3", "#d5ebbd", "#afd994", "#77c471", "#459d58", "#207846", "#105131"]
)
GREEN.set_bad("#d9d9de")
PBOUNDS = [-0.0001, 0.0001, 5.0001, 15.0001, 30.0001, 50.0001, 75.0001, 100.0001]
PNORM = BoundaryNorm(PBOUNDS, GREEN.N)
TOOL_UPPER = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 6.0]
TOOL_COLORS = [
    "#b899cf",
    "#a279c3",
    "#8752b0",
    "#74329b",
    "#601c82",
    "#4b0a69",
    "#36004f",
]
TOOL_WIDTHS = [1.8, 2.0, 2.2, 2.5, 2.8, 3.1, 3.3]


def readl(path):
    return [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]


def clean(obj):
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, np.generic):
        return clean(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    return obj


def writej(path, obj):
    path.write_text(
        json.dumps(clean(obj), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def finish(fig, stem, out):
    for suffix in ["png", "pdf"]:
        target = out / f"{stem}.{suffix}"
        pending = out / f"{stem}.pending.{suffix}"
        fig.savefig(pending, dpi=200 if suffix == "png" else None, bbox_inches="tight")
        pending.replace(target)
        # Some file adapters can leave a stale temporary directory entry.
        if pending.exists():
            pending.unlink()
    plt.close(fig)


def border_style(value):
    if value <= 0:
        return None
    assert value <= TOOL_UPPER[-1] + 1e-9, (
        "Expand the common tool legend for a new corpus."
    )
    k = int(np.searchsorted(TOOL_UPPER, value - 1e-9, side="left"))
    return TOOL_COLORS[k], TOOL_WIDTHS[k]


def outline_cell(ax, x, y, value):
    style = border_style(value)
    if style is None:
        return
    color, width = style
    # A thin white separation maintains contrast against both pale and dark green.
    ax.add_patch(
        Rectangle(
            (x - 0.43, y - 0.43),
            0.86,
            0.86,
            fill=False,
            edgecolor="white",
            linewidth=width + 1.5,
            joinstyle="miter",
            zorder=4,
        )
    )
    ax.add_patch(
        Rectangle(
            (x - 0.43, y - 0.43),
            0.86,
            0.86,
            fill=False,
            edgecolor=color,
            linewidth=width,
            joinstyle="miter",
            zorder=5,
        )
    )


def grid(
    ax, values, labels, name, calls=None, cmap=GREEN, norm=PNORM, last_row_gray=False
):
    a = np.asarray(values, float)
    ax.imshow(
        np.ma.masked_invalid(a),
        cmap=cmap,
        norm=norm,
        aspect="auto",
        interpolation="nearest",
        zorder=0,
    )
    if last_row_gray:
        # Unresolved is the final row of the same grid, directly below P10.
        # Keep its existing 0--100 gray scale; it is not an eleventh Purpose.
        unresolved = np.ma.masked_all_like(a)
        unresolved[-1, :] = a[-1, :]
        gray = plt.get_cmap("Greys").copy()
        gray.set_bad((0, 0, 0, 0))
        ax.imshow(
            unresolved,
            cmap=gray,
            norm=Normalize(0, 100),
            aspect="auto",
            interpolation="nearest",
            zorder=1,
        )
    ax.set_xticks([-0.5, 4.5, 9.5], ["0", ".5", "1"])
    ax.set_yticks(range(a.shape[0]), labels, fontsize=9)
    ax.tick_params(length=0, labelsize=9)
    ax.set_xticks(np.arange(-0.5, 10, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, a.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2, zorder=2)
    ax.tick_params(which="minor", length=0)
    if last_row_gray:
        # A white 0% cell must remain visible: absence of unresolved Episodes
        # is a measured zero, not a missing row or unavailable observation.
        for x in range(a.shape[1]):
            ax.add_patch(
                Rectangle(
                    (x - 0.5, a.shape[0] - 1.5),
                    1,
                    1,
                    fill=False,
                    edgecolor="#d7d7dc",
                    linewidth=0.6,
                    zorder=3,
                )
            )
    for s in ax.spines.values():
        s.set_visible(False)
    if name:
        ax.set_title(name, fontsize=13, fontweight="bold", pad=12)
    for (y, x), value in np.ndenumerate(a):
        if calls is not None:
            outline_cell(ax, x, y, calls[y, x])
        is_unresolved = last_row_gray and y == a.shape[0] - 1
        if np.isfinite(value) and (value >= 0.5 or is_unresolved):
            text_color = (
                "white" if value > 30 else ("#4c4c55" if is_unresolved else "#25432e")
            )
            ax.text(
                x,
                y,
                str(int(np.floor(value + 0.5))),
                ha="center",
                va="center",
                fontsize=7.5,
                color=text_color,
                zorder=8,
            )


def legends(fig, count_mode=False):
    cax = fig.add_axes([0.27, 0.178, 0.55, 0.017])
    bar = matplotlib.colorbar.ColorbarBase(
        cax,
        cmap=GREEN,
        norm=PNORM,
        boundaries=PBOUNDS,
        spacing="uniform",
        orientation="horizontal",
    )
    bar.set_ticks((np.array(PBOUNDS[:-1]) + PBOUNDS[1:]) / 2)
    bar.set_ticklabels(["0", ">0–5", ">5–15", ">15–30", ">30–50", ">50–75", ">75–100"])
    bar.ax.tick_params(length=0, labelsize=8)
    bar.outline.set_visible(False)
    bar.set_label(
        "Green / cell number: primary Move occurrences per 100 Move-visible Episodes"
        if count_mode
        else "Green / cell number: within-bin Episode frequency (%)",
        fontsize=9,
        labelpad=6,
    )
    lax = fig.add_axes([0.20, 0.067, 0.72, 0.065])
    lax.set_xlim(-0.6, 7.7)
    lax.set_ylim(-0.7, 0.85)
    lax.axis("off")
    values = [0, 0.05, 0.2, 0.4, 0.75, 1.5, 3, 5]
    labels = ["0", ">0–.1", ">.1–.25", ">.25–.5", ">.5–1", ">1–2", ">2–4", ">4–6"]
    for i, (v, label) in enumerate(zip(values, labels)):
        lax.add_patch(
            Rectangle(
                (i - 0.25, 0.08),
                0.50,
                0.56,
                facecolor=GREEN(PNORM(45)),
                edgecolor="white",
                lw=1,
            )
        )
        style = border_style(v)
        if style:
            color, width = style
            lax.add_patch(
                Rectangle(
                    (i - 0.25, 0.08),
                    0.50,
                    0.56,
                    fill=False,
                    edgecolor="white",
                    lw=width + 1.5,
                )
            )
            lax.add_patch(
                Rectangle(
                    (i - 0.25, 0.08), 0.50, 0.56, fill=False, edgecolor=color, lw=width
                )
            )
        lax.text(i, -0.15, label, ha="center", va="top", fontsize=8)
    fig.text(
        0.20,
        0.061,
        "Purple outline: mean distinct retained call IDs / attempt / category / bin; color and width share these fixed steps.",
        fontsize=9,
    )


def matrices(data):
    bymodel = {}
    for model in MODELS:
        ts = [t for t in data["traces"] if t["model"] == model]
        pcall = np.array(
            [
                [
                    np.mean(
                        [t["tool_calls_by_purpose_bin"].get(f"{p}|{k}", 0) for t in ts]
                    )
                    for k in range(10)
                ]
                for p in data["purpose_codes"]
            ]
        )
        bcall = np.array(
            [
                [
                    np.mean(
                        [t["tool_calls_by_behavior_bin"].get(f"{b}|{k}", 0) for t in ts]
                    )
                    for k in range(10)
                ]
                for b in data["behavior_codes"]
            ]
        )
        ratios = []
        move_shares = []
        for t in ts:
            numer = np.array(t["behavior_move_counts"], float)
            denom = np.array(t["method_visible_episodes_per_bin"], float)
            ratios.append(
                np.divide(
                    numer, denom, out=np.full_like(numer, np.nan), where=denom > 0
                )
                * 100
            )
            # Each primary Move contributes once, including repeated Behaviors.
            # Normalize inside each drawing/bin, then give contributing drawings
            # equal weight. A bin without recorded Moves is missing, not zero.
            total_moves = numer.sum(axis=0)
            move_shares.append(
                np.divide(
                    numer,
                    total_moves,
                    out=np.full_like(numer, np.nan),
                    where=total_moves > 0,
                )
                * 100
            )
        stack = np.array(ratios)
        n = np.sum(np.isfinite(stack), axis=0)
        counts = np.divide(
            np.nansum(stack, axis=0), n, out=np.full_like(stack[0], np.nan), where=n > 0
        )
        share = mean_available(move_shares)
        supported = np.any(np.isfinite(share), axis=0)
        assert np.allclose(share[:, supported].sum(axis=0), 100), (
            "Behavior shares must sum to 100% in each supported bin."
        )
        if np.any(supported):
            assert np.nanmin(share) >= -1e-9 and np.nanmax(share) <= 100 + 1e-9
        bymodel[model] = {
            "purpose_linked_calls": pcall,
            "behavior_linked_calls": bcall,
            "primary_move_occurrences_per100_visible_episodes": counts,
            "primary_move_share": share,
        }
    return bymodel


def paper_outline(ax, x, y, value, cell_pt):
    style = border_style(value)
    if style is None:
        return
    color, width = style
    scale = cell_pt / 20.0
    for edge, lw, z in [("white", (width + 1.5) * scale, 4), (color, width * scale, 5)]:
        ax.add_patch(
            Rectangle(
                (x - 0.455, y - 0.455),
                0.91,
                0.91,
                fill=False,
                edgecolor=edge,
                linewidth=lw,
                joinstyle="miter",
                zorder=z,
            )
        )


def plot_category_paper(
    data, cb, derived, out, width_mm=180.0, cell_values=False, kind="purpose"
):
    """Lay out five 10-by-10 grids in physical units, with square cells.

    Category definitions remain fixed. Purpose retains its
    discrete green scale; Behavior retains its continuous green scale.
    For Purpose, unresolved Episodes remain in the denominator but are hidden.
    Behavior shows the percentage of recorded Moves assigned to each category,
    retaining repeated occurrences and equally weighting contributing drawings.
    Border widths are uniformly scaled to the physical cell size.
    Explanatory prose belongs in the figure captions.
    """
    is_behavior = kind == "behavior"
    iou_scores, iou_sources = {}, {}
    if not is_behavior:
        path = ROOT / "data/observation_mesh_iou.json"
        source = path.read_bytes()
        for model in MODELS:
            value = json.loads(source)[model]
            if value is None or not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(
                    f"Mean mesh IoU must be finite and within [0, 1]: {path}"
                )
            iou_scores[model] = value
        iou_sources[str(path.relative_to(ROOT.parent))] = hashlib.sha256(
            source
        ).hexdigest()
    codes = [v["display_id"] for v in cb[kind].values()]
    labels = [
        v["name_en"] if is_behavior else PAPER_PURPOSE_NAMES.get(k, v["name_en"])
        for k, v in cb[kind].items()
    ]
    green = plt.get_cmap("Greens") if is_behavior else GREEN
    frequency_norm = Normalize(0, 100) if is_behavior else PNORM
    n_rows = len(labels)
    label_pt = 7.5
    label_mm = (
        max(
            TextPath((0, 0), label, size=label_pt).get_extents().width
            for label in labels
        )
        * 25.4
        / 72
    )
    code_x_mm, label_x_mm = 1.3, 8.3
    left_mm = label_x_mm + label_mm + 1.5
    gap_mm, legend_gap_mm, legend_width_mm, right_mm = 1.8, 2.0, 11.0, 0.8
    cell_mm = (
        width_mm - left_mm - 4 * gap_mm - legend_gap_mm - legend_width_mm - right_mm
    ) / 50
    if cell_mm < 1.5:
        raise ValueError(
            "Width is too small for five panels and full category labels; use at least 150 mm."
        )
    bottom_mm, top_mm = 5.0, 6.0 if is_behavior else 9.0
    grid_height_mm = n_rows * cell_mm
    height_mm = bottom_mm + grid_height_mm + top_mm
    cell_pt = cell_mm * 72 / 25.4
    number_pt = min(5.2, 0.64 * cell_pt)
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4))
    label_ax = fig.add_axes(
        [0, bottom_mm / height_mm, left_mm / width_mm, grid_height_mm / height_mm]
    )
    label_ax.set_xlim(0, left_mm)
    label_ax.set_ylim(n_rows - 0.5, -0.5)
    label_ax.axis("off")
    for y, (code, label) in enumerate(zip(codes, labels)):
        label_ax.text(
            code_x_mm,
            y,
            code,
            ha="left",
            va="center",
            fontsize=7.0,
            fontweight="bold",
            color="#53565b",
        )
        label_ax.text(
            label_x_mm,
            y,
            label,
            ha="left",
            va="center",
            fontsize=label_pt,
            color="#222429",
        )
    title_pad = 3.0 if is_behavior else 13.0
    label_ax.set_title(
        "Behavior" if is_behavior else "Purpose",
        x=label_x_mm / left_mm,
        ha="left",
        fontsize=9.0,
        fontweight="bold",
        pad=title_pad,
    )
    geometry_errors = []
    for col, model in enumerate(MODELS):
        left = left_mm + col * (10 * cell_mm + gap_mm)
        ax = fig.add_axes(
            [
                left / width_mm,
                bottom_mm / height_mm,
                10 * cell_mm / width_mm,
                grid_height_mm / height_mm,
            ]
        )
        met = data["metrics"][model]
        values = np.asarray(
            derived[model]["primary_move_share"]
            if is_behavior
            else met["purpose_share"],
            float,
        )
        calls = derived[model][
            "behavior_linked_calls" if is_behavior else "purpose_linked_calls"
        ]
        ax.imshow(
            values,
            cmap=green,
            norm=frequency_norm,
            aspect="equal",
            interpolation="nearest",
            zorder=0,
        )
        ax.set_xticks([-0.5, 4.5, 9.5], ["0", ".5", "1"])
        ax.set_yticks([])
        ax.tick_params(axis="x", length=0, pad=1.4, labelsize=6.2)
        # Keep tick positions at the actual bin boundaries; move only their text
        # 1.3 mm inward so adjacent model panels do not read as a joined "1 0".
        first_tick, last_tick = ax.get_xticklabels()[0], ax.get_xticklabels()[-1]
        first_tick.set_ha("left")
        last_tick.set_ha("right")
        first_tick.set_transform(
            first_tick.get_transform()
            + ScaledTranslation(1.3 / 25.4, 0, fig.dpi_scale_trans)
        )
        last_tick.set_transform(
            last_tick.get_transform()
            + ScaledTranslation(-1.3 / 25.4, 0, fig.dpi_scale_trans)
        )
        ax.set_xticks(np.arange(-0.5, 10, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", color="white", linewidth=0.06 * cell_pt, zorder=2)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(NAMES[col], fontsize=9.0, fontweight="bold", pad=title_pad)
        if not is_behavior:
            ax.annotate(
                f"IoU {iou_scores[model]:.3f}",
                xy=(0.5, 1),
                xycoords="axes fraction",
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.5,
                color="#666a70",
            )
        for (y, x), value in np.ndenumerate(values):
            if is_behavior and (value == 0 or not np.isfinite(value)):
                ax.add_patch(
                    Rectangle(
                        (x - 0.5, y - 0.5),
                        1,
                        1,
                        facecolor="#f1f3f2" if value == 0 else "#e9e9e9",
                        edgecolor="none",
                        zorder=1,
                    )
                )
            paper_outline(ax, x, y, calls[y, x], cell_pt)
            if (
                cell_values
                and np.isfinite(value)
                and value > 0
                and (is_behavior or value >= 0.5)
            ):
                color = (
                    "white"
                    if (value >= 58 if is_behavior else value > 30)
                    else "#25432e"
                )
                number = (
                    cell_text(value) if is_behavior else str(int(np.floor(value + 0.5)))
                )
                text_width = TextPath((0, 0), number, size=1).get_extents().width
                fitted_pt = (
                    min(number_pt, 0.82 * cell_pt / text_width)
                    if is_behavior
                    else number_pt
                )
                ax.text(
                    x,
                    y,
                    number,
                    fontsize=fitted_pt,
                    ha="center",
                    va="center",
                    color=color,
                    zorder=8,
                )
        p0, px, py = ax.transData.transform([(0, 0), (1, 0), (0, 1)])
        geometry_errors.append(
            abs(np.linalg.norm(px - p0) / np.linalg.norm(py - p0) - 1)
        )
    grids_width_mm = 50 * cell_mm + 4 * gap_mm

    # One uninterrupted color bar per encoding, retaining the corresponding
    # continuous or discrete mapping used in the cells.
    legend_left_mm = left_mm + grids_width_mm + legend_gap_mm
    tool_cmap = ListedColormap(["#ffffff"] + TOOL_COLORS)
    tool_bounds = [-0.0001, 0.0001] + [v + 0.0001 for v in TOOL_UPPER]
    tool_norm = BoundaryNorm(tool_bounds, tool_cmap.N)
    bar_y_mm, bar_h_mm = bottom_mm + 1.0, grid_height_mm - 2.0
    for offset, cmap, norm, bounds, title, upper_label in [
        (
            2.0,
            green,
            frequency_norm,
            None if is_behavior else PBOUNDS,
            "Frequency",
            "100%",
        ),
        (7.5, tool_cmap, tool_norm, tool_bounds, "Tool calls", "6"),
    ]:
        cax = fig.add_axes(
            [
                (legend_left_mm + offset) / width_mm,
                bar_y_mm / height_mm,
                2.1 / width_mm,
                bar_h_mm / height_mm,
            ]
        )
        bar = matplotlib.colorbar.ColorbarBase(
            cax,
            cmap=cmap,
            norm=norm,
            boundaries=bounds,
            spacing="proportional",
            orientation="vertical",
            ticks=[],
        )
        bar.outline.set_edgecolor("#c4c8ca")
        bar.outline.set_linewidth(0.25)
        cax.tick_params(which="both", length=0)
        fig.text(
            (legend_left_mm + offset - 0.9) / width_mm,
            (bar_y_mm + bar_h_mm / 2) / height_mm,
            title,
            rotation=90,
            ha="center",
            va="center",
            fontsize=6.5,
        )
        for y, word, va in [
            (bar_y_mm + bar_h_mm + 0.65, upper_label, "bottom"),
            (bar_y_mm - 0.65, "0", "top"),
        ]:
            fig.text(
                (legend_left_mm + offset + 1.05) / width_mm,
                y / height_mm,
                word,
                ha="center",
                va=va,
                fontsize=6.2,
                color="#45494d",
            )

    # Preserve physical size for inclusion at \textwidth; no title or caption in the artwork.
    stem = "observation_behaviors" if is_behavior else "observation_purposes"
    save_appendix_figure(fig, stem, out)
    if is_behavior:
        return {
            "file": stem + ".pdf",
            "width_mm": width_mm,
            "height_mm": height_mm,
            "cell_size_mm": cell_mm,
            "category_font_pt": label_pt,
            "cell_number_font_pt": number_pt,
            "square_cell_max_relative_error": max(geometry_errors),
            "model_layout": "row",
            "cell_values_shown": cell_values,
            "repeated_moves_retained": True,
            "frequency_unit": "Percentage of all recorded Moves in the drawing/bin",
            "frequency_aggregation": "Equal mean across drawings with at least one recorded Move in the bin",
            "frequency_scale": "linear Greens from 0 to 100 percent",
            "legend_position": "right",
            "legend_endpoints": {"frequency": ["0", "100%"], "tool_calls": ["0", "6"]},
            "support_strips_shown": False,
            "behavior_codes_alignment": "left",
            "x_tick_label_inset_mm": 1.3,
            "x_axis_title": None,
            "title_and_explanatory_subtitles": False,
        }
    return {
        "width_mm": width_mm,
        "height_mm": height_mm,
        "cell_size_mm": cell_mm,
        "iou_annotation": {
            "metric": "mesh_iou",
            "aggregation": "scored",
            "values": iou_scores,
            "source_sha256": iou_sources,
            "font_pt": 6.5,
        },
        "category_font_pt": label_pt,
        "cell_number_font_pt": number_pt,
        "tool_width_scale": cell_pt / 20.0,
        "tool_widths_pt": [width * cell_pt / 20.0 for width in TOOL_WIDTHS],
        "square_cell_max_relative_error": max(geometry_errors),
        "p1_to_p10_numbers_shown": cell_values,
        "unresolved_numbers_shown": False,
        "unresolved_row_shown": False,
        "unresolved_in_denominator": True,
        "purpose_display_names": PAPER_PURPOSE_NAMES,
        "codebook_category_names_unchanged": True,
        "legend_type": "two_vertical_bars_numeric_endpoints",
        "legend_endpoints": {
            "frequency": ["0", "100%"],
            "calls_per_attempt": ["0", "6"],
        },
        "legend_spacing": "proportional_to_numeric_intervals",
        "purpose_codes_alignment": "left",
        "x_tick_label_inset_mm": 1.3,
        "x_axis_title": None,
        "x_axis_definition_in_caption": True,
        "legend_color_mapping_unchanged": True,
        "legend_position": "right",
        "title_and_explanatory_subtitles": False,
    }


def plot_purpose_paper(data, cb, derived, out, width_mm=180.0, cell_values=False):
    return plot_category_paper(data, cb, derived, out, width_mm, cell_values, "purpose")


def plot_behavior_paper(data, cb, derived, out, width_mm=180.0):
    return plot_category_paper(data, cb, derived, out, width_mm, True, "behavior")


def plot_outlines(
    data,
    cb,
    derived,
    out,
    only="all",
    layout="paper",
    width_mm=180.0,
    cell_values=False,
):
    cases = [
        (
            "purpose",
            "purpose_share",
            "observation_purposes",
            "Purpose frequency with linked tool use",
            False,
        ),
        (
            "behavior",
            "behavior_primary_conditional_incidence",
            "behavior_tools_outline",
            "Behavior presence with linked tool use",
            False,
        ),
        (
            "behavior",
            None,
            "behavior_occurrences_tools_outline",
            "Behavior occurrences with linked tool use",
            True,
        ),
    ]
    paper_info = None
    for kind, field, stem, title, count_mode in cases:
        if only != "all" and kind != only:
            continue
        if kind == "purpose" and layout == "paper":
            paper_info = plot_purpose_paper(
                data, cb, derived, out, width_mm, cell_values
            )
            continue
        is_b = kind == "behavior"
        fig = plt.figure(figsize=(20, 9.8 if is_b else 9.1))
        gs = fig.add_gridspec(
            3 if is_b else 1,
            5,
            left=0.165,
            right=0.987,
            bottom=0.285,
            top=0.82,
            height_ratios=[10, 0.85, 0.65] if is_b else [11],
            wspace=0.18,
            hspace=0.37,
        )
        labels = [f"{v['display_id']}  {v['name_en']}" for v in cb[kind].values()]
        if not is_b:
            labels.append("Unresolved P (%)")
        for col, model in enumerate(MODELS):
            met = data["metrics"][model]
            values = (
                derived[model]["primary_move_occurrences_per100_visible_episodes"]
                if count_mode
                else met[field]
            )
            if count_mode and np.nanmax(values) > 100.0001:
                raise ValueError(
                    "Expand the legacy occurrence scale when values exceed 100 per 100 Episodes."
                )
            calls = derived[model][
                "behavior_linked_calls" if is_b else "purpose_linked_calls"
            ]
            if not is_b:
                values = np.vstack([values, met["purpose_unresolved_share"]])
                calls = np.vstack([calls, np.zeros(data["bins"])])
            ax = fig.add_subplot(gs[0, col])
            grid(
                ax,
                values,
                labels if col == 0 else [""] * len(labels),
                NAMES[col],
                calls=calls,
                last_row_gray=not is_b,
            )
            if is_b:
                support = fig.add_subplot(gs[1, col])
                grid(
                    support,
                    [met["method_visibility"]],
                    ["Move-visible\nEpisodes (%)"] if col == 0 else [""],
                    "",
                )
                n_ax = fig.add_subplot(gs[2, col])
                n_ax.axis("off")
                for k, n in enumerate(met["contributing_behavior_traces"]):
                    n_ax.text(
                        (k + 0.5) / 10,
                        0.5,
                        str(int(n)),
                        ha="center",
                        va="center",
                        fontsize=8,
                    )
                if col == 0:
                    n_ax.text(
                        -0.04,
                        0.5,
                        "Contributing\ndrawings / 20",
                        ha="right",
                        va="center",
                        fontsize=8,
                    )
        fig.suptitle(title, x=0.165, ha="left", y=0.978, fontsize=21, fontweight="bold")
        if count_mode:
            subtitle = "Each primary Move contributes one occurrence; repeated instances of the same B within an Episode are retained."
        elif is_b:
            subtitle = "An Episode contributes at most once to each primary B. Purple shows linked calls in that same cell."
        else:
            subtitle = "One primary Purpose per Episode. Green retains within-bin frequency; purple shows linked calls in the same cell."
        fig.text(0.165, 0.924, subtitle, fontsize=11)
        fig.text(
            0.165,
            0.89,
            "Green: drawing-equal means"
            + (
                " among visible bin records."
                if is_b
                else " across 20 matched drawings."
            )
            + "  Purple: all 20 drawings; fixed common steps, with visibly purple low-frequency borders.",
            fontsize=10,
            color="#46404b",
        )
        legends(fig, count_mode)
        fig.text(
            0.165,
            0.012,
            "Horizontal axis is retained Episode progress, not elapsed time. Border width and color encode the same tool-frequency quantity.\n"
            "IDs are deduplicated within trace/category/bin; cells may share an ID and cannot be summed. B tool attribution uses primary labels only.",
            fontsize=8.5,
            color="#46404b",
        )
        finish(fig, stem, out)
    return paper_info


# Standalone aggregation and Appendix outputs restored on 2026-10-30.
# This code reads fixed assignments only; it does not recode or execute evidence.
import csv
import textwrap
from collections import defaultdict
from io import BytesIO

FINE_ROWS = [
    ("P_INTERPRET", "symbols", "P2  Symbols"),
    ("P_INTERPRET", "drawing_2d", "P2  2D drawing"),
    ("P_INTERPRET", "spatial_3d", "P2  3D structure"),
    ("P_INTERPRET", "integrated", "P2  Integrated"),
    ("P_INTERPRET", None, "P2  Subtype unspecified"),
    ("P_QUANTIFY", "image_2d", "P3  2D image values"),
    ("P_QUANTIFY", "profile_2d", "P3  2D profile values"),
    ("P_QUANTIFY", "spatial_3d", "P3  3D quantities"),
    ("P_QUANTIFY", "construction_coordinates", "P3  Construction coordinates"),
    ("P_QUANTIFY", "integrated", "P3  Integrated"),
    ("P_QUANTIFY", None, "P3  Subtype unspecified"),
]
P_DEFS = [
    "Make input drawing evidence available for observation.",
    "Determine which shape or structure the drawing represents.",
    "Determine geometric values, positions, or numeric relations.",
    "Choose a CAD representation, construction route, or scope.",
    "Construct an initial model or a new geometric feature.",
    "Evaluate a candidate or model, or locate a discrepancy.",
    "Change or repair an already adopted model or its source.",
    "Prepare a model representation for inspection.",
    "Enable or recover technical resources and procedures.",
    "Meet the required artifact and delivery conditions.",
]
B_DEFS = [
    "Retrieve, display, or reframe existing visual evidence.",
    "Read information present in the source drawing or pixels.",
    "Derive or estimate new quantities from numeric relations.",
    "Interpret or compare evidence using geometric relations.",
    "Formulate or adopt a modeling choice or strategy.",
    "Write or change CAD geometry definitions.",
    "Execute a candidate or query a model's geometric state.",
    "Generate visual evidence from CAD for inspection.",
    "Inspect or operate implementation resources and procedures.",
    "Save, export, or hand off an artifact as a substantive action.",
]
CHILD_LABELS = {
    "source": "Drawing source",
    "metadata": "Metadata",
    "symbols": "Symbols",
    "drawing_2d": "2D drawing",
    "spatial_3d": "3D structure / quantities",
    "integrated": "Integrated",
    "image_2d": "2D image values",
    "profile_2d": "2D profile values",
    "construction_coordinates": "Construction coordinates",
    "representation": "Representation",
    "operations": "Operations / order",
    "scope": "Scope",
    "adoption": "Adoption",
    "initial": "Initial model",
    "add_feature": "New feature",
    "assembly": "Assembly",
    "feasibility": "Feasibility",
    "integrity": "Integrity",
    "fidelity": "Drawing fidelity",
    "diagnosis": "Diagnosis",
    "geometry": "Geometry",
    "parameter": "Parameter",
    "model_source": "Model source",
    "projection": "Projection",
    "section": "Section",
    "overlay": "Overlay",
    "presentation": "Presentation",
    "capability": "Capability",
    "support": "Support",
    "recovery": "Recovery",
    "file_contract": "File / variable contract",
    "export": "Export",
    "handoff": "Handoff",
    "source_image": "Drawing image",
    "model_image": "Existing CAD image",
    "reframe": "Crop / reframe",
    "raster": "Pixel extraction",
    "annotation": "Annotation reading",
    "visual_measure": "Visual measurement",
    "calibrate_convert": "Scale / conversion",
    "analytic": "Analytic / constraint solving",
    "fit_search": "Fitting / search",
    "direct_arithmetic": "Arithmetic",
    "spatial_inference": "Spatial inference",
    "hypothesis_compare": "Hypothesis comparison",
    "numeric_compare": "Numeric comparison",
    "model_compare": "Model-drawing comparison",
    "representation_plan": "Representation plan",
    "adopt_parameter": "Parameter adoption",
    "approximate_scope": "Approximation / scope",
    "choose_strategy": "Strategy",
    "sketch": "Planar sketch",
    "solid_boolean": "Solid / Boolean operations",
    "edge_treatment": "Edge treatment",
    "transform_pattern": "Transform / pattern",
    "parameter_edit": "Parameter edit",
    "geometry_edit": "Geometry edit",
    "compound_cad": "Compound CAD",
    "aggregate": "Aggregate properties",
    "local": "Local queries",
    "trial_execute": "Trial execution",
    "projection_render": "Projection / render",
    "true_section": "True section",
    "edge_sampling": "Edge sampling",
    "visualization_code": "Visualization code",
    "capability_probe": "Capability probe",
    "source_read": "Source reading",
    "file_metadata": "File metadata",
    "support_edit": "Support edits",
    "runtime_recovery": "Runtime recovery",
    "model_export": "Model export",
    "source_save": "Source saving",
    "final_handoff": "Final handoff",
}
REFS = {
    "fig:appendix_taxonomy": {
        "file": "taxonomy_overview.pdf",
        "content": "Purpose and Behavior definitions with subcategories",
    },
    "fig:appendix_geometry_domains": {
        "file": "observation_purposes_p2p3.pdf",
        "content": "All P2/P3 subcategories over Episode position",
    },
    "fig:appendix_behavior": {
        "file": "observation_behaviors.pdf",
        "content": "Behavior shares among recorded Moves and linked tool use; one horizontal row",
    },
    "fig:observation": {
        "file": "observation_purposes.pdf",
        "content": "Main-paper Purpose frequency and tool use",
    },
}


def mean_available(arrays):
    a = np.asarray(arrays, float)
    n = np.sum(np.isfinite(a), axis=0)
    return np.divide(
        np.nansum(a, axis=0), n, out=np.full(a.shape[1:], np.nan), where=n > 0
    )


def compute_fixed_assignments(episodes, moves, cb, bins=10):
    """Fixed counting definitions reconstructed without the absent plot_stage_c.py.

    Progress is i/(N-1), i=0..N-1. Bin is min(9,floor(10*i/(N-1))).
    Purpose denominators include all Episodes, including unresolved ones.
    Behavior denominators include Episodes with at least one recorded Move.
    Tool IDs are deduplicated separately in each trace/category/bin.
    """
    pc = list(cb["purpose"])
    bc = list(cb["behavior"])
    pi = {p: i for i, p in enumerate(pc)}
    bi = {b: i for i, b in enumerate(bc)}
    ep_by_key = {e["episode_key"]: e for e in episodes}
    assert len(ep_by_key) == len(episodes), "Duplicate Episode keys"
    assert len({m["move_key"] for m in moves}) == len(moves), "Duplicate Move keys"
    by_trace = defaultdict(list)
    by_ep = defaultdict(list)
    for e in episodes:
        assert e["purpose_id"] is None or e["purpose_id"] in pi
        by_trace[e["trace_key"]].append(e)
    for m in moves:
        assert m["episode_key"] in ep_by_key, "Orphan Move"
        e = ep_by_key[m["episode_key"]]
        assert m["model"] == e["model"] and m["trace_key"] == e["trace_key"]
        assert m["parent_purpose_id"] == e["purpose_id"], "Parent-Purpose mismatch"
        assert m["behavior_id"] in bi, (
            "Unresolved/new Behavior requires explicit handling"
        )
        assert all(isinstance(x, str) for x in (m.get("tool_call_ids") or []))
        by_ep[m["episode_key"]].append(m)
    traces = []
    for tk, ee in sorted(by_trace.items()):
        ee = sorted(ee, key=lambda e: e["episode_index"])
        n = len(ee)
        assert [e["episode_index"] for e in ee] == list(range(n))
        ec = np.zeros(bins, int)
        visible = np.zeros(bins, int)
        pcount = np.zeros((len(pc), bins), int)
        unknown = np.zeros(bins, int)
        bcount = np.zeros((len(bc), bins), int)
        bpresence = np.zeros_like(bcount)
        fine = np.zeros((len(FINE_ROWS), bins), int)
        p_calls = defaultdict(set)
        b_calls = defaultdict(set)
        for i, e in enumerate(ee):
            k = min(bins - 1, int(bins * i / (n - 1))) if n > 1 else bins // 2
            mm = by_ep[e["episode_key"]]
            assert len(mm) == e["n_moves"], "Stored Move count disagrees with rows"
            ec[k] += 1
            visible[k] += bool(mm)
            p = e["purpose_id"]
            if p is None:
                unknown[k] += 1
            else:
                pcount[pi[p], k] += 1
            for j, (parent, child, _) in enumerate(FINE_ROWS):
                fine[j, k] += p == parent and e.get("purpose_subcode") == child
            for b in {m["behavior_id"] for m in mm}:
                bpresence[bi[b], k] += 1
            for m in mm:
                b = m["behavior_id"]
                bcount[bi[b], k] += 1
                ids = m.get("tool_call_ids") or []
                b_calls[f"{b}|{k}"].update(ids)
                if p is not None:
                    p_calls[f"{p}|{k}"].update(ids)
        assert np.all(ec > 0), (
            "A trace has an empty temporal bin; do not silently zero-fill"
        )
        assert np.array_equal(pcount.sum(axis=0) + unknown, ec)
        assert np.all(bpresence <= visible[None, :]) and np.all(bpresence <= bcount)
        assert bcount.sum() == sum(len(by_ep[e["episode_key"]]) for e in ee)
        traces.append(
            {
                "trace_key": tk,
                "model": ee[0]["model"],
                "sample_id": ee[0]["sample_id"],
                "n_episodes": n,
                "episodes_per_bin": ec,
                "method_visible_episodes_per_bin": visible,
                "purpose_episode_counts": pcount,
                "purpose_unresolved_counts": unknown,
                "behavior_move_counts": bcount,
                "behavior_episode_counts": bpresence,
                "fine_purpose_counts": fine,
                "tool_calls_by_purpose_bin": {k: len(v) for k, v in p_calls.items()},
                "tool_calls_by_behavior_bin": {k: len(v) for k, v in b_calls.items()},
            }
        )
    metrics = {}
    observability = []
    samples = []
    assert {e["model"] for e in episodes} == set(MODELS)
    for model, name in zip(MODELS, NAMES):
        ts = [t for t in traces if t["model"] == model]
        assert len(ts) == 20, "Expected 20 matched drawings per model"
        samples.append({t["sample_id"] for t in ts})
        presence = []
        for t in ts:
            v = t["method_visible_episodes_per_bin"]
            presence.append(
                np.divide(
                    t["behavior_episode_counts"],
                    v,
                    out=np.full((len(bc), bins), np.nan),
                    where=v > 0,
                )
                * 100
            )
        met = {
            "purpose_share": np.mean(
                [t["purpose_episode_counts"] / t["episodes_per_bin"] * 100 for t in ts],
                axis=0,
            ),
            "purpose_unresolved_share": np.mean(
                [
                    t["purpose_unresolved_counts"] / t["episodes_per_bin"] * 100
                    for t in ts
                ],
                axis=0,
            ),
            "method_visibility": np.mean(
                [
                    t["method_visible_episodes_per_bin"] / t["episodes_per_bin"] * 100
                    for t in ts
                ],
                axis=0,
            ),
            "contributing_behavior_traces": np.sum(
                [t["method_visible_episodes_per_bin"] > 0 for t in ts], axis=0
            ),
            "behavior_primary_conditional_incidence": mean_available(presence),
            "fine_purpose_share": np.mean(
                [t["fine_purpose_counts"] / t["episodes_per_bin"] * 100 for t in ts],
                axis=0,
            ),
        }
        assert np.allclose(
            met["purpose_share"].sum(axis=0) + met["purpose_unresolved_share"], 100
        )
        assert np.allclose(
            met["fine_purpose_share"][:5].sum(axis=0),
            met["purpose_share"][pi["P_INTERPRET"]],
        )
        assert np.allclose(
            met["fine_purpose_share"][5:].sum(axis=0),
            met["purpose_share"][pi["P_QUANTIFY"]],
        )
        metrics[model] = met
        em = [e for e in episodes if e["model"] == model]
        mm = [m for m in moves if m["model"] == model]
        zero = sum(not by_ep[e["episode_key"]] for e in em)
        observability.append(
            {
                "model": model,
                "name": name,
                "episodes": len(em),
                "moves": len(mm),
                "zero_move_episodes": zero,
                "zero_move_percent": 100 * zero / len(em),
                "unresolved_purpose": sum(e["purpose_id"] is None for e in em),
            }
        )
    assert all(x == samples[0] for x in samples), (
        "Drawings are not matched across models"
    )
    assert sum(np.sum(t["behavior_move_counts"]) for t in traces) == len(moves)
    return {
        "bins": bins,
        "purpose_codes": pc,
        "behavior_codes": bc,
        "traces": traces,
        "metrics": metrics,
        "observability": observability,
    }


def save_appendix_figure(fig, stem, out):
    for ext in ["png", "pdf"]:
        buffer = BytesIO()
        fig.savefig(buffer, format=ext, dpi=230, facecolor="white")
        payload = buffer.getvalue()
        pending = out / f"{stem}.pending.{ext}"
        pending.write_bytes(payload)
        pending.replace(out / f"{stem}.{ext}")
        if pending.exists():
            pending.unlink()
    plt.close(fig)


def plot_taxonomy(cb, out):
    fig = plt.figure(figsize=(7.2, 7.65))
    lefts = [0.025, 0.52]
    width = 0.455
    top = 0.936
    rh = 0.0889
    for col, (axis, defs, color) in enumerate(
        [("purpose", P_DEFS, "#225d8a"), ("behavior", B_DEFS, "#247352")]
    ):
        x = lefts[col]
        fig.text(
            x,
            0.978,
            axis.title(),
            fontsize=12,
            fontweight="bold",
            color=color,
            va="top",
        )
        fig.text(
            x,
            0.952,
            "Immediate objective of an Episode"
            if axis == "purpose"
            else "Recorded method of a Move",
            fontsize=7.5,
            va="top",
        )
        for i, (key, entry) in enumerate(cb[axis].items()):
            y = top - i * rh
            ax = fig.add_axes([x, y - rh + 0.003, width, rh - 0.003])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")
            ax.axhline(0.99, color="#c5d3d8", linewidth=0.65)
            title = PAPER_PURPOSE_NAMES[key] if axis == "purpose" else entry["name_en"]
            ax.text(
                0.005,
                0.91,
                entry["display_id"],
                fontsize=8.2,
                fontweight="bold",
                color=color,
                va="top",
            )
            ax.text(
                0.12,
                0.91,
                title,
                fontsize=8,
                fontweight="bold",
                color="#182e3a",
                va="top",
            )
            definition = textwrap.fill(defs[i], width=57)
            ax.text(
                0.12,
                0.68,
                definition,
                fontsize=6.9,
                linespacing=1.05,
                va="top",
                color="#263942",
            )
            children = []
            for child in entry["children"]:
                lab = CHILD_LABELS[child]
                if child == "spatial_3d":
                    lab = "3D structure" if key == "P_INTERPRET" else "3D quantities"
                children.append(lab)
            ax.text(
                0.12,
                0.48 - definition.count("\n") * 0.13,
                textwrap.fill(" / ".join(children), width=65),
                fontsize=6.3,
                linespacing=1.1,
                va="top",
                color="#53646c",
            )
    fig.text(
        0.025,
        0.022,
        "Indented labels are optional refinements. A supported parent may be assigned without a subtype.",
        fontsize=7,
        color="#475b65",
    )
    save_appendix_figure(fig, "taxonomy_overview", out)


def cell_text(v):
    if not np.isfinite(v) or v == 0:
        return ""
    # Avoid turning an exact half into a downward round through floating error.
    return "<1" if v < 1 else str(int(np.floor(v + 0.5 + 1e-9)))


def appendix_grid(ax, a, labels, title, calls=None):
    a = np.asarray(a, float)
    n = a.shape[0]
    green = plt.get_cmap("Greens")
    for r in range(n):
        for b in range(10):
            v = a[r, b]
            face = (
                "#f1f3f2"
                if v == 0
                else ("#e9e9e9" if np.isnan(v) else green(np.clip(v / 100, 0, 1)))
            )
            ax.add_patch(
                Rectangle(
                    (b + 0.035, r + 0.035), 0.93, 0.93, facecolor=face, edgecolor="none"
                )
            )
            if calls is not None and calls[r, b] > 0:
                k = min(int(np.searchsorted(TOOL_UPPER, calls[r, b] - 1e-9)), 6)
                lw = 0.65 + 0.07 * k
                ax.add_patch(
                    Rectangle(
                        (b + 0.045, r + 0.045),
                        0.91,
                        0.91,
                        fill=False,
                        edgecolor="white",
                        linewidth=lw + 1,
                    )
                )
                ax.add_patch(
                    Rectangle(
                        (b + 0.045, r + 0.045),
                        0.91,
                        0.91,
                        fill=False,
                        edgecolor=TOOL_COLORS[k],
                        linewidth=lw,
                    )
                )
            ax.text(
                b + 0.5,
                r + 0.52,
                cell_text(v),
                ha="center",
                va="center",
                fontsize=5.8,
                color="white" if v >= 58 else "#233a32",
            )
    ax.set_xlim(0, 10)
    ax.set_ylim(n, 0)
    ax.set_aspect("equal")
    ax.set_yticks(np.arange(n) + 0.5, labels, fontsize=6.5)
    ax.set_xticks([0, 5, 10], ["0", ".5", "1"], fontsize=7)
    ax.tick_params(axis="both", length=0, pad=3)
    xt = ax.get_xticklabels()
    xt[0].set_ha("left")
    xt[-1].set_ha("right")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=6)


def appendix_legend(fig, x, y, w, h, behavior):
    ax = fig.add_axes([x, y, w, h])
    ax.axis("off")
    ax.text(0, 0.98, "Green cells", fontsize=8.5, fontweight="bold", va="top")
    ax.text(
        0,
        0.87,
        "Moves per 100\nMove-visible Episodes"
        if behavior
        else "Percentage of all\nEpisodes in the bin",
        fontsize=7.2,
        va="top",
    )
    ca = fig.add_axes([x, y + h * 0.54, w * 0.90, h * 0.10])
    bar = matplotlib.colorbar.ColorbarBase(
        ca,
        cmap=plt.get_cmap("Greens"),
        norm=Normalize(0, 100),
        orientation="horizontal",
    )
    bar.set_ticks([0, 50, 100])
    bar.ax.tick_params(labelsize=6.5, length=2, pad=2)
    bar.outline.set_linewidth(0.4)
    if behavior:
        ax.text(0, 0.43, "Purple outlines", fontsize=8.5, fontweight="bold", va="top")
        ax.text(
            0, 0.32, "Linked tool calls\nper attempt and cell", fontsize=7.2, va="top"
        )
        for j, c in enumerate(TOOL_COLORS):
            ax.add_patch(
                Rectangle(
                    (j * 0.125, 0.04),
                    0.105,
                    0.085,
                    facecolor="white",
                    edgecolor=c,
                    linewidth=0.65 + 0.07 * j,
                )
            )
        for j, s in enumerate([".1", ".25", ".5", "1", "2", "4", "6"]):
            ax.text(j * 0.125 + 0.0525, -0.01, s, fontsize=6, ha="center", va="top")
        ax.text(
            0,
            -0.11,
            "Upper bound of each positive-call band",
            fontsize=6,
            ha="left",
            va="top",
        )
    else:
        ax.text(
            0,
            0.34,
            "All P2/P3 subtypes\nare shown. Blank cells\nare zero. Subtype\nuncertainty is retained.",
            fontsize=7.2,
            va="top",
            linespacing=1.5,
        )


def plot_geometry_domains(
    data,
    cb,
    out,
    width_mm=180.0,
    cell_values=True,
    stem="observation_purposes_p2p3",
    layout="row",
):
    """Presentation-only P2/P3 revision: left-aligned labels and a compact legend.

    The underlying per-drawing/all-Episode percentages and their equal-weight
    average across 20 drawings are unchanged. Explanatory prose is in the caption.
    """
    horizontal = layout == "row"
    label_pt = 7.0 if horizontal else 7.2
    codes = [r[2].split(None, 1)[0] for r in FINE_ROWS]
    labels = [r[2].split(None, 1)[1] for r in FINE_ROWS]
    code_x_mm, label_x_mm = 1.3, 8.3
    label_width_mm = (
        max(TextPath((0, 0), s, size=label_pt).get_extents().width for s in labels)
        * 25.4
        / 72
    )
    left_mm = label_x_mm + label_width_mm + 2.0
    gap_mm = 1.8 if horizontal else 2.5
    right_mm = 10.0 if horizontal else 1.0
    cols = 5 if horizontal else 3
    panel_mm = (width_mm - left_mm - (cols - 1) * gap_mm - right_mm) / cols
    cell_mm = panel_mm / 10
    n = len(FINE_ROWS)
    grid_h_mm = n * cell_mm
    top_mm, bottom_mm, row_gap_mm = 6.0, (5.0 if horizontal else 4.0), 9.0
    height_mm = (
        top_mm + bottom_mm + grid_h_mm
        if horizontal
        else top_mm + bottom_mm + row_gap_mm + 2 * grid_h_mm
    )
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4))
    green = plt.get_cmap("Greens")
    norm = Normalize(0, 100)
    number_pt = (
        min(5.1, cell_mm * 72 / 25.4 * 0.73)
        if horizontal
        else min(6.2, cell_mm * 72 / 25.4 * 0.61)
    )
    grid_errors = []
    label_start_errors = []
    for row in [0] if horizontal else [0, 1]:
        y_mm = (
            bottom_mm
            if horizontal
            else bottom_mm + (grid_h_mm + row_gap_mm if row == 0 else 0)
        )
        la = fig.add_axes(
            [0, y_mm / height_mm, left_mm / width_mm, grid_h_mm / height_mm]
        )
        la.set_xlim(0, left_mm)
        la.set_ylim(n, 0)
        la.axis("off")
        for j, (code, label) in enumerate(zip(codes, labels)):
            t = la.text(
                code_x_mm,
                j + 0.5,
                code,
                ha="left",
                va="center",
                fontsize=6.5 if horizontal else 7.0,
                fontweight="bold",
                color="#53565b",
            )
            la.text(
                label_x_mm,
                j + 0.5,
                label,
                ha="left",
                va="center",
                fontsize=label_pt,
                color="#222429",
            )
            label_start_errors.append(t.get_position()[0] - code_x_mm)
    for ix, (model, name) in enumerate(zip(MODELS, NAMES)):
        row = 0 if horizontal or ix < 3 else 1
        col = ix if horizontal or ix < 3 else ix - 3
        x_mm = left_mm + col * (panel_mm + gap_mm)
        y_mm = (
            bottom_mm
            if horizontal
            else bottom_mm + (grid_h_mm + row_gap_mm if row == 0 else 0)
        )
        ax = fig.add_axes(
            [
                x_mm / width_mm,
                y_mm / height_mm,
                panel_mm / width_mm,
                grid_h_mm / height_mm,
            ]
        )
        a = np.asarray(data["metrics"][model]["fine_purpose_share"], float)
        assert a.shape == (n, 10)
        for (j, k), v in np.ndenumerate(a):
            face = (
                "#f1f3f2" if v == 0 else ("#e9e9e9" if np.isnan(v) else green(norm(v)))
            )
            ax.add_patch(
                Rectangle(
                    (k + 0.035, j + 0.035), 0.93, 0.93, facecolor=face, edgecolor="none"
                )
            )
            if cell_values:
                number = cell_text(v)
                small_pt = (
                    min(number_pt, cell_mm * 72 / 25.4 * 0.62)
                    if horizontal and number == "<1"
                    else number_pt
                )
                ax.text(
                    k + 0.5,
                    j + 0.52,
                    number,
                    ha="center",
                    va="center",
                    fontsize=small_pt,
                    color="white" if v >= (65 if horizontal else 58) else "#233a32",
                )
        ax.axhline(5, color="#75868b", linewidth=0.6)
        ax.set_xlim(0, 10)
        ax.set_ylim(n, 0)
        ax.set_aspect("equal")
        ax.set_yticks([])
        ax.set_xticks([0, 5, 10], ["0", ".5", "1"], fontsize=6.2 if horizontal else 7)
        ax.tick_params(axis="both", length=0, pad=2.8)
        first, last = ax.get_xticklabels()[0], ax.get_xticklabels()[-1]
        first.set_ha("left")
        last.set_ha("right")
        first.set_transform(
            first.get_transform()
            + ScaledTranslation(1.0 / 25.4, 0, fig.dpi_scale_trans)
        )
        last.set_transform(
            last.get_transform()
            + ScaledTranslation(-1.0 / 25.4, 0, fig.dpi_scale_trans)
        )
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(
            name, fontsize=8.6 if horizontal else 9.5, fontweight="bold", pad=4
        )
        p0, px, py = ax.transData.transform([(0, 0), (1, 0), (0, 1)])
        grid_errors.append(abs(np.linalg.norm(px - p0) / np.linalg.norm(py - p0) - 1))
    # A right-hand scale in the one-row view; the unused sixth panel in the grid.
    legend_x = (
        width_mm - right_mm + 4.5
        if horizontal
        else left_mm + 2 * (panel_mm + gap_mm) + panel_mm * 0.43
    )
    legend_y = bottom_mm + 1.8 if horizontal else bottom_mm + grid_h_mm * 0.17
    legend_h = grid_h_mm - 3.6 if horizontal else grid_h_mm * 0.65
    bar_width = 2.0 if horizontal else 2.7
    ca = fig.add_axes(
        [
            legend_x / width_mm,
            legend_y / height_mm,
            bar_width / width_mm,
            legend_h / height_mm,
        ]
    )
    bar = matplotlib.colorbar.ColorbarBase(
        ca, cmap=green, norm=norm, orientation="vertical", ticks=[0, 100]
    )
    if horizontal:
        bar.set_ticks([])
        for value, yy, va in [
            ("100%", legend_y + legend_h + 0.7, "bottom"),
            ("0", legend_y - 0.7, "top"),
        ]:
            fig.text(
                (legend_x + bar_width / 2) / width_mm,
                yy / height_mm,
                value,
                ha="center",
                va=va,
                fontsize=6.2,
            )
    else:
        bar.ax.set_yticklabels(["0", "100%"])
        bar.ax.tick_params(labelsize=7, length=0, pad=3)
    bar.outline.set_edgecolor("#b7c0c2")
    bar.outline.set_linewidth(0.4)
    fig.text(
        (legend_x - (1.7 if horizontal else 3.0)) / width_mm,
        (legend_y + legend_h / 2) / height_mm,
        "Frequency",
        rotation=90,
        ha="center",
        va="center",
        fontsize=6.8 if horizontal else 8,
    )
    save_appendix_figure(fig, stem, out)
    return {
        "width_mm": width_mm,
        "height_mm": height_mm,
        "cell_size_mm": cell_mm,
        "model_layout": layout,
        "purpose_code_alignment": "left",
        "subcategory_label_alignment": "left",
        "purpose_code_x_mm": code_x_mm,
        "subcategory_label_x_mm": label_x_mm,
        "cell_values_shown": cell_values,
        "cell_value_unit": "percent",
        "p2_p3_separator_scope": "heatmap_only",
        "number_font_pt": number_pt,
        "subcategory_font_pt": label_pt,
        "legend": "Frequency with 0 and 100% endpoints; explanations in caption",
        "numeric_arrays_changed": False,
        "square_cell_max_relative_error": max(grid_errors),
        "label_start_max_error_mm": max(abs(v) for v in label_start_errors),
    }


def plot_appendix_heatmap(
    data,
    cb,
    derived,
    out,
    behavior,
    geometry_cell_values=True,
    width_mm=180.0,
    geometry_layout="row",
):
    if not behavior:
        return plot_geometry_domains(
            data, cb, out, width_mm, geometry_cell_values, layout=geometry_layout
        )
    return plot_behavior_paper(data, cb, derived, out, width_mm)


def write_numeric_tables(data, derived, cb, tables):
    writej(tables / "computed_metrics.json", data)
    writej(
        tables / "outline_matrices.json",
        {
            "models": derived,
            "purpose_ids": data["purpose_codes"],
            "behavior_ids": data["behavior_codes"],
            "tool_upper_bounds": TOOL_UPPER,
            "tool_colors": TOOL_COLORS,
            "tool_widths_pt": TOOL_WIDTHS,
            "same_B_repetitions_retained_in_occurrence_view": True,
            "same_B_repetitions_retained_in_share_view": True,
            "behavior_share_denominator": "All recorded Moves in each drawing/bin; equal mean over drawings with a positive denominator",
            "primary_move_conservation_count": sum(
                o["moves"] for o in data["observability"]
            ),
            "secondary_label_call_attribution_inferred": False,
        },
    )
    with (tables / "observability.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data["observability"][0]))
        w.writeheader()
        w.writerows(data["observability"])
    with (tables / "figure_cells.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["figure", "model", "category", "bin", "value", "tool_calls_per_attempt"]
        )
        for m in MODELS:
            for name, arr, labels, calls in [
                (
                    "observation_purposes",
                    data["metrics"][m]["purpose_share"],
                    data["purpose_codes"],
                    derived[m]["purpose_linked_calls"],
                ),
                (
                    "observation_behaviors",
                    derived[m]["primary_move_share"],
                    data["behavior_codes"],
                    derived[m]["behavior_linked_calls"],
                ),
                (
                    "observation_purposes_p2p3",
                    data["metrics"][m]["fine_purpose_share"],
                    [r[2] for r in FINE_ROWS],
                    None,
                ),
            ]:
                for r, label in enumerate(labels):
                    for k in range(10):
                        w.writerow(
                            [
                                name,
                                m,
                                label,
                                k,
                                arr[r, k],
                                "" if calls is None else calls[r, k],
                            ]
                        )


def reference_contact_sheet(out):
    if not all((out / v["file"]).exists() for v in REFS.values()):
        return
    fig = plt.figure(figsize=(12, 10))
    gs = fig.add_gridspec(
        2, 2, left=0.015, right=0.985, bottom=0.02, top=0.96, wspace=0.09, hspace=0.12
    )
    for ax, (ref, info) in zip(
        [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)], REFS.items()
    ):
        ax.imshow(plt.imread(out / Path(info["file"]).with_suffix(".png")))
        ax.axis("off")
        ax.set_title(ref + "\n" + info["file"], fontsize=10, fontweight="bold", pad=8)
    fig.savefig(out / "figure_reference_sheet.png", dpi=150, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description="Reproduce paper figures from the fixed Episode/Move assignments. No external plot_stage_c.py is needed."
    )
    ap.add_argument("--base", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "figures")
    ap.add_argument(
        "--only",
        choices=[
            "paper",
            "all",
            "purpose",
            "behavior",
            "appendix",
            "geometry",
            "geometry-row",
        ],
        default="paper",
        help="paper: the four referenced figures (default); behavior: observation_behaviors only; all: also the two original Behavior overview figures.",
    )
    ap.add_argument("--layout", choices=["paper", "review"], default="paper")
    ap.add_argument("--width-mm", type=float, default=180.0)
    ap.add_argument("--cell-values", choices=["show", "hide"], default="hide")
    ap.add_argument(
        "--geometry-cell-values",
        choices=["show", "hide", "both"],
        default="show",
        help="P2/P3 figure values. both also writes observation_purposes_p2p3_no_values.",
    )
    ap.add_argument(
        "--geometry-layout",
        choices=["row", "grid"],
        default="row",
        help="P2/P3 layout: five models in one row (default), or the earlier 3+2 grid.",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tables = args.out.parent / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    ep = readl(args.base / "episode_assignments.jsonl")
    mv = readl(args.base / "move_assignments.jsonl")
    cb = json.loads((args.base / "codebook.json").read_text())
    data = compute_fixed_assignments(ep, mv, cb, 10)
    derived = matrices(data)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    paper_info = None
    geometry_info = None
    behavior_info = None
    if args.only in ["paper", "all", "purpose"]:
        family = "purpose" if args.only == "paper" else args.only
        paper_info = plot_outlines(
            data,
            cb,
            derived,
            args.out,
            only=family,
            layout=args.layout,
            width_mm=args.width_mm,
            cell_values=args.cell_values == "show",
        )
    if args.only in ["paper", "all", "appendix"]:
        plot_taxonomy(cb, args.out)
        geometry_info = plot_appendix_heatmap(
            data,
            cb,
            derived,
            args.out,
            False,
            args.geometry_cell_values != "hide",
            args.width_mm,
            args.geometry_layout,
        )
        behavior_info = plot_behavior_paper(data, cb, derived, args.out, args.width_mm)
    if args.only == "behavior":
        behavior_info = plot_behavior_paper(data, cb, derived, args.out, args.width_mm)
    if args.only == "geometry":
        geometry_info = plot_geometry_domains(
            data,
            cb,
            args.out,
            args.width_mm,
            args.geometry_cell_values != "hide",
            layout=args.geometry_layout,
        )
    if args.only == "geometry-row":
        geometry_info = plot_geometry_domains(
            data,
            cb,
            args.out,
            args.width_mm,
            args.geometry_cell_values != "hide",
            "observation_purposes_p2p3",
            "row",
        )
    if geometry_info is not None and args.geometry_cell_values == "both":
        geometry_info["comparison_without_values"] = plot_geometry_domains(
            data,
            cb,
            args.out,
            args.width_mm,
            False,
            "observation_purposes_p2p3_no_values",
            "row" if args.only == "geometry-row" else args.geometry_layout,
        )
    write_numeric_tables(data, derived, cb, tables)
    writej(tables / "reference_map.json", REFS)
    sources = [
        args.base / n
        for n in [
            "episode_assignments.jsonl",
            "move_assignments.jsonl",
            "codebook.json",
        ]
    ]
    writej(
        tables / "run_manifest.json",
        {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "n_episodes": len(ep),
            "n_moves": len(mv),
            "n_traces": len(data["traces"]),
            "source_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
            },
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "aggregation_implementation": "Standalone restoration of documented definitions; original plot_stage_c.py was not attached.",
            "comparison_with_previous_matrix_file": "Unavailable; no byte-identical reproduction claim.",
            "checks": {
                "unique_episode_move_ids": True,
                "move_parent_links_match": True,
                "stored_move_counts_match": True,
                "primary_moves_conserved": True,
                "purpose_plus_unresolved_sum_100": True,
                "subtype_sums_match_parents": True,
                "behavior_move_shares_sum_100_in_supported_bins": True,
                "twenty_matched_drawings_per_model": True,
            },
            "progress": "min(9, floor(10*i/(N-1))) for zero-based Episode ordinal i; singleton -> bin 5",
            "purpose_denominator": "all Episodes in each trace/bin, including unresolved Purpose; equal mean over 20 drawings",
            "behavior_denominator": "All recorded Moves in each drawing/bin; equal mean over drawings with at least one recorded Move",
            "tool_counting": "distinct retained Move-linked call IDs per trace/primary category/bin; equal mean over all 20 drawings",
            "figure_selection": args.only,
            "layout": args.layout,
            "paper_layout": paper_info,
            "geometry_layout": geometry_info,
            "behavior_layout": behavior_info,
            "semantic_classification": False,
            "llm_calls": False,
            "quoted_cad_code_executed": False,
        },
    )
    if args.only not in ["geometry", "geometry-row", "behavior"]:
        reference_contact_sheet(args.out)
    print(
        json.dumps(
            {
                "figures": str(args.out),
                "n_episodes": len(ep),
                "n_moves": len(mv),
                "n_traces": len(data["traces"]),
                "selection": args.only,
            }
        )
    )


if __name__ == "__main__":
    main()
