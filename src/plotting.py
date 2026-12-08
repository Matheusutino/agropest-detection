"""Shared figure style (static matplotlib figures for the paper)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Fixed categorical order (reference palette slots 1-4); color follows the entity, never its rank.
# Identity is never color-alone: each model also has its own marker and line style.
MODEL_ORDER = ["yolov8s", "yolo26s", "dfine_s", "rfdetr_s"]
MODEL_LABEL = {"yolov8s": "YOLOv8-S", "yolo26s": "YOLO26-S", "dfine_s": "D-FINE-S", "rfdetr_s": "RF-DETR-S"}
MODEL_COLOR = {"yolov8s": "#257de0", "yolo26s": "#f47230", "dfine_s": "#00b894", "rfdetr_s": "#f2a600"}
MODEL_MARKER = {"yolov8s": "o", "yolo26s": "s", "dfine_s": "D", "rfdetr_s": "^"}
MODEL_LS = {"yolov8s": "-", "yolo26s": "--", "dfine_s": "-.", "rfdetr_s": ":"}
TEXT = "#333333"
GRID = "#e5e5e5"


def setup():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.edgecolor": "#999999", "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
        # manuscript font (Arial; metric-compatible fallbacks), also for mathtext italics; TrueType embedding in PDF
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "pdf.fonttype": 42,
    })


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))  # figures are PDF only
    plt.close(fig)


setup()
