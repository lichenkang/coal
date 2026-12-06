#!/usr/bin/env python3
"""Recreate the E7 result figures from the saved CSV files (no model fitting).

From the repository root:
    python experiment/e7/plot_e7_results.py
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "e7_output")
CLASS_ORDER = [
    "Zigzag", "Mountain", "Mountain-zigzag mixed", "Smooth descending",
    "Micro-wave", "Waveform", "Smooth sloping", "Zigzag-mountain mixed",
    "Invalid",
]
CHANNELS = (
    ("displacement", "Displacement"),
    ("derivative", "Derivative"),
    ("observed_mask", "Observed mask"),
)


def _read_csv(filename, required_columns):
    path = os.path.join(RESULT_DIR, filename)
    with open(path, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = set(required_columns) - set(reader.fieldnames or ())
        if missing:
            raise ValueError("%s is missing columns: %s" % (
                path, ", ".join(sorted(missing))))
        rows = list(reader)
    if not rows:
        raise ValueError("No result rows found in %s" % path)
    return rows


def _save_importance():
    rows = _read_csv(
        "table7_xgboost_feature_importance.csv", ("feature", "mean_gain"))
    top = sorted(rows, key=lambda row: float(row["mean_gain"]))[-20:]
    figure, axis = plt.subplots(figsize=(10, 8))
    axis.barh(
        [row["feature"] for row in top],
        [float(row["mean_gain"]) for row in top], color="tab:blue")
    axis.set_xlabel("Mean XGBoost gain across seeds")
    axis.set_title("CoalCurve-ST XGBoost descriptor importance")
    figure.tight_layout()
    figure.savefig(os.path.join(RESULT_DIR, "figure6a_xgboost_importance.pdf"))
    plt.close(figure)


def _save_embeddings():
    rows = _read_csv(
        "table7_test_embeddings.csv",
        ("true_class", "tsne_component_1", "tsne_component_2"))
    figure, axis = plt.subplots(figsize=(9, 7))
    for class_name in CLASS_ORDER:
        class_rows = [row for row in rows if row["true_class"] == class_name]
        if class_rows:
            axis.scatter(
                [float(row["tsne_component_1"]) for row in class_rows],
                [float(row["tsne_component_2"]) for row in class_rows],
                s=24, alpha=0.75, label=class_name)
    axis.set_title("CoalCurve-ST sequence embeddings (t-SNE, test split)")
    axis.set_xlabel("t-SNE component 1")
    axis.set_ylabel("t-SNE component 2")
    axis.legend(title="Ground-truth class", fontsize=8, frameon=False)
    figure.tight_layout()
    figure.savefig(os.path.join(
        RESULT_DIR, "figure6b_sequence_embeddings_tsne.pdf"))
    plt.close(figure)


def _save_attribution_profiles():
    rows = _read_csv(
        "table7_class_attribution_profiles.csv",
        ("class", "n_test_curves", "elapsed_time_min")
        + tuple(channel + "_mean_absolute_ig" for channel, _ in CHANNELS))
    figure, axes = plt.subplots(
        len(CLASS_ORDER), 1, figsize=(11, 17), sharex=True)
    for axis, class_name in zip(axes, CLASS_ORDER):
        class_rows = sorted(
            (row for row in rows if row["class"] == class_name),
            key=lambda row: float(row["elapsed_time_min"]))
        if not class_rows:
            raise ValueError("Missing attribution profile for %s" % class_name)
        times = [float(row["elapsed_time_min"]) for row in class_rows]
        for channel, label in CHANNELS:
            axis.plot(
                times,
                [float(row[channel + "_mean_absolute_ig"])
                 for row in class_rows],
                linewidth=0.9, label=label)
        axis.set_ylabel(class_name, fontsize=8)
        axis.text(
            0.99, 0.9, "n=%s" % class_rows[0]["n_test_curves"],
            ha="right", va="top", transform=axis.transAxes, fontsize=7)
    axes[0].legend(loc="upper left", ncol=3, fontsize=8, frameon=False)
    axes[-1].set_xlabel("Elapsed time since 30-minute re-zero (min)")
    figure.supylabel("Mean absolute Integrated Gradients")
    figure.suptitle(
        "Class-wise temporal attribution magnitude (test split)", y=1.002)
    figure.tight_layout()
    figure.savefig(os.path.join(
        RESULT_DIR, "figure6c_sequence_attributions.pdf"),
        bbox_inches="tight")
    plt.close(figure)


def main():
    _save_importance()
    _save_embeddings()
    _save_attribution_profiles()
    print("Recreated E7 figures as PDFs in %s" % RESULT_DIR)


if __name__ == "__main__":
    main()
