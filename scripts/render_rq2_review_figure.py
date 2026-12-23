"""Render the completed pre-adjudication RQ2 reviewer-agreement figure."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

LABELS = (
    "specification",
    "retrieval",
    "planning",
    "generation",
    "execution",
    "repair",
    "other",
    "unclear_multi_causal",
)
SHORT = ("Spec.", "Retrieval", "Planning", "Generation", "Execution", "Repair", "Other", "Unclear")
INK, SECONDARY, TEAL, GRID = "#171717", "#5E6462", "#1F6F5F", "#E4E7E5"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_matrix(path: Path) -> np.ndarray:
    values: dict[tuple[str, str], int] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            values[(row["reviewer_a_primary"], row["reviewer_b_primary"])] = int(row["count"])
    matrix = np.array([[values[(left, right)] for right in LABELS] for left in LABELS], dtype=int)
    if matrix.shape != (8, 8) or int(matrix.sum()) != 127:
        raise ValueError("expected an 8x8 matrix containing 127 packets")
    return matrix


def render(matrix: np.ndarray, output_dir: Path) -> list[Path]:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": SECONDARY,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    cmap = LinearSegmentedColormap.from_list("tracecalib_teal", ["#F7FAF9", "#B8D4CD", TEAL])
    fig = plt.figure(figsize=(6.82, 3.63), constrained_layout=True)
    grid = fig.add_gridspec(1, 2, width_ratios=(1.18, 1.0), wspace=0.18)

    ax0 = fig.add_subplot(grid[0, 0])
    image = ax0.pcolormesh(
        np.arange(9) - 0.5,
        np.arange(9) - 0.5,
        matrix,
        cmap=cmap,
        vmin=0,
        vmax=max(1, int(matrix.max())),
        shading="flat",
        edgecolors="white",
        linewidth=0.8,
    )
    ax0.set_aspect("equal")
    ax0.set_xlim(-0.5, 7.5)
    ax0.set_ylim(7.5, -0.5)
    ax0.set_title("(a) Primary-label cross-tabulation", loc="left", fontweight="semibold", pad=8)
    ax0.set_xlabel("Reviewer B")
    ax0.set_ylabel("Reviewer A")
    ax0.set_xticks(range(8), SHORT, rotation=42, ha="right", rotation_mode="anchor")
    ax0.set_yticks(range(8), SHORT)
    threshold = matrix.max() * 0.48
    for row in range(8):
        for column in range(8):
            value = int(matrix[row, column])
            ax0.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                fontsize=7.2,
                fontweight="semibold" if value else "normal",
                color="white" if value > threshold else INK,
            )
    colorbar = fig.colorbar(image, ax=ax0, fraction=0.045, pad=0.025)
    colorbar.set_label("Packets", labelpad=4)
    colorbar.outline.set_edgecolor(GRID)

    counts_a, counts_b = matrix.sum(axis=1), matrix.sum(axis=0)
    ax1 = fig.add_subplot(grid[0, 1])
    y = np.arange(8)
    for index, (a_count, b_count) in enumerate(zip(counts_a, counts_b, strict=True)):
        ax1.plot([a_count, b_count], [index, index], color="#B8BFBC", linewidth=1.2, zorder=1)
    ax1.scatter(counts_a, y, s=27, color=SECONDARY, marker="o", zorder=3)
    ax1.scatter(
        counts_b, y, s=32, facecolors="white", edgecolors=TEAL, linewidths=1.4, marker="D", zorder=4
    )
    for index, (a_count, b_count) in enumerate(zip(counts_a, counts_b, strict=True)):
        ax1.annotate(
            str(int(a_count)),
            (a_count, index),
            xytext=(-5, -9),
            textcoords="offset points",
            ha="center",
            fontsize=6.8,
            color=SECONDARY,
        )
        ax1.annotate(
            str(int(b_count)),
            (b_count, index),
            xytext=(5, 5),
            textcoords="offset points",
            ha="center",
            fontsize=6.8,
            color=TEAL,
        )
    ax1.set_title("(b) Marginal label distributions", loc="left", fontweight="semibold", pad=8)
    ax1.set_xlabel("Packets")
    ax1.set_yticks(y, SHORT)
    ax1.invert_yaxis()
    ax1.set_xlim(-1, max(int(counts_a.max()), int(counts_b.max())) + 6)
    ax1.grid(axis="x", color=GRID, linewidth=0.7)
    ax1.spines[["top", "right", "left"]].set_visible(False)
    ax1.tick_params(axis="y", length=0)
    ax1.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="", color=SECONDARY, label="Reviewer A"),
            Line2D(
                [],
                [],
                marker="D",
                linestyle="",
                markerfacecolor="white",
                markeredgecolor=TEAL,
                label="Reviewer B",
            ),
        ],
        loc="lower right",
        frameon=False,
        borderaxespad=0.2,
        fontsize=7.2,
    )
    fig.text(
        0.5,
        -0.01,
        "127 packets per reviewer; 87 exact matches and 40 disagreements before adjudication.",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color=SECONDARY,
    )

    stem = output_dir / "fig8_rq2_reviewer_agreement"
    outputs = [stem.with_suffix(".pdf"), stem.with_suffix(".svg"), stem.with_suffix(".png")]
    fig.savefig(outputs[0], bbox_inches="tight", pad_inches=0.04)
    fig.savefig(outputs[1], bbox_inches="tight", pad_inches=0.04)
    fig.savefig(outputs[2], dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    grayscale = output_dir / "fig8_rq2_reviewer_agreement_grayscale.png"
    from PIL import Image

    with Image.open(outputs[2]) as source:
        source.convert("L").save(grayscale)
    outputs.append(grayscale)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agreement-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    matrix_path = args.agreement_dir / "primary_disagreement_matrix.csv"
    report_path = args.agreement_dir / "agreement_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "PASS_COMPLETE_PRE_ADJUDICATION_AGREEMENT" or report.get(
        "adjudication_performed"
    ):
        raise ValueError(
            "renderer accepts only the completed, unadjudicated RQ2 agreement artifact"
        )
    outputs = render(read_matrix(matrix_path), args.output_dir)
    provenance = {
        "schema_version": "rq2-reviewer-agreement-figure-v1",
        "status": "PASS_COMPLETE_PRE_ADJUDICATION",
        "scope": "descriptive reviewer agreement; not adjudicated consensus",
        "source_sha256": {
            str(matrix_path): sha256(matrix_path),
            str(report_path): sha256(report_path),
        },
        "outputs_sha256": {str(path): sha256(path) for path in outputs},
        "visual_design": {
            "final_width_mm": 178,
            "panels": ["count heatmap", "paired marginal distribution"],
            "palette": {"ink": INK, "secondary": SECONDARY, "focal": TEAL, "structure": GRID},
            "selected_references": ["Rank 10 - confusion heatmap", "Rank 4 - compact comparison"],
        },
    }
    (args.agreement_dir / "fig8_rq2_reviewer_agreement_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "PASS", "outputs": [str(path) for path in outputs]}, indent=2))


if __name__ == "__main__":
    main()
