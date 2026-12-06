#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E1: Dataset and curve statistics (design.md §2.3 E1)

Outputs (under experiment/e1_output/):
  Tab.1  dataset_summary.csv / dataset_summary.tex
  Fig.1  fig1_examples_per_class.pdf   (example curve per class + mean±std band)
Run from the repo root:  python experiment/e1_dataset_statistics.py
Only reads data/ and database.db; does not modify anything.
"""

import ast
import os
import re
import sqlite3
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ paths
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
DB_PATH = os.path.join(ROOT, "database.db")
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "experiment", "e1_output")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42  # embed TrueType fonts in the PDF

# ------------------------------------------------------------------ constants
# display order of the 9 classes (design.md §0)
CLASS_ORDER = [
    "Zigzag", "Mountain", "Mountain-zigzag mixed", "Smooth descending", "Micro-wave",
    "Waveform", "Smooth sloping", "Zigzag-mountain mixed", "Invalid",
]
CLASS_ZH = {
    "之字型": "Zigzag", "山型": "Mountain", "山之混合型": "Mountain-zigzag mixed",
    "平滑下降型": "Smooth descending", "微波型": "Micro-wave", "波形": "Waveform",
    "平滑斜降型": "Smooth sloping", "之山混合型": "Zigzag-mountain mixed",
    "无效数据": "Invalid",
}
CLASS_EN = {label: label for label in CLASS_ORDER}

# ------------------------------------------------------------------ data loading
def load_db() -> pd.DataFrame:
    columns = ["id", "type_info", "file_name", "furnace",
               "data_length", "xml_data"]
    with sqlite3.connect(DB_PATH) as con:
        df = pd.read_sql(
            "SELECT %s FROM recipes_data_mingxi" %
            ", ".join('"%s"' % column for column in columns),
            con)
    df["type_info"] = df["type_info"].replace(CLASS_ZH)

    def split_for_file(path):
        basename = os.path.basename(path)
        for split in ("train", "test"):
            if os.path.exists(os.path.join(DATA_DIR, split, basename)):
                return split
        return "train"

    df["split"] = df["file_name"].map(split_for_file)
    return df


def parse_curve(xml_data: str) -> np.ndarray:
    """xml_data column: python-list text of displacement re-zeroed at 30 min, 1 pt/s."""
    return np.asarray(ast.literal_eval(xml_data), dtype=float)


def parse_xml_series(path: str, tag: str):
    """Parse a <Tag> ... <BindingEntity><X>..</X><Y>..</Y> ... series from an XML file."""
    with open(path, encoding="utf-8", errors="ignore") as fh:
        text = fh.read()
    m = re.search(r"<%s>(.*?)</%s>" % (tag, tag), text, re.S)
    if not m:
        return None, None
    body = m.group(1)
    xs = [float(v) for v in re.findall(r"<X>([-\d.eE+]+)</X>", body)]
    ys = [float(v) for v in re.findall(r"<Y>([-\d.eE+]+)</Y>", body)]
    return np.asarray(xs), np.asarray(ys)


# ------------------------------------------------------------------ Tab. 1
def table1(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split in ["train", "test", "all"]:
        d = df if split == "all" else df[df["split"] == split]
        row = {"split": split, "n_curves": len(d),
               # pair by file_name only: tijiaoshijian differs between the
               # Front/Back rows of the same XML in 1433/2282 pairs.
               "n_cases": d["file_name"].nunique(),
               "n_front": (d["furnace"] == "Front").sum(),
               "n_back": (d["furnace"] == "Back").sum()}
        row["len_mean"] = d["data_length"].mean()
        row["len_std"] = d["data_length"].std()
        row["n_invalid"] = (d["type_info"] == "无效数据").sum()
        rows.append(row)
    summary = pd.DataFrame(rows)

    # class counts per split
    counts = df.pivot_table(index="type_info", columns="split", values="id",
                            aggfunc="count", fill_value=0)
    counts = counts.reindex(CLASS_ORDER)
    counts["en"] = [CLASS_EN[c] for c in counts.index]
    counts = counts[["en", "train", "test", "missing"]]
    counts.to_csv(os.path.join(OUT_DIR, "table1_class_counts.csv"),
                  encoding="utf-8-sig")
    summary.to_csv(os.path.join(OUT_DIR, "table1_split_summary.csv"),
                   index=False, encoding="utf-8-sig")

    # unpaired rows check (design.md §0: 4569 rows ≈ 2284 cases, one row unpaired).
    # Pair by file_name only: tijiaoshijian differs between the Front and Back
    # rows of the same XML in 1433/2282 paired files, so it cannot pair rows.
    g = df.groupby("file_name")["furnace"].apply(set)
    unpaired = g[g.map(len) == 1]
    with open(os.path.join(OUT_DIR, "table1_pair_check.txt"), "w", encoding="utf-8") as fh:
        fh.write("cases: %d, unpaired cases (single furnace): %d\n" % (len(g), len(unpaired)))
        for key in unpaired.index:
            fh.write("unpaired: %s %s\n" % key)

    # LaTeX fragment
    tex = ["\\begin{tabular}{lrrrr}", "\\toprule",
           "Class (en) & Train & Test & Missing & Total \\\\", "\\midrule"]
    for cls, r in counts.iterrows():
        tex.append("%s & %d & %d & %d & %d \\\\" % (
            r["en"], r["train"], r["test"], r["missing"], r[["train", "test", "missing"]].sum()))
    tot = summary.set_index("split").reindex(["train", "test", "missing", "all"])["n_curves"].fillna(0).astype(int)
    tex += ["\\midrule",
            "Total curves & %d & %d & %d & %d \\\\" % tuple(tot),
            "\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(OUT_DIR, "table1_class_counts.tex"), "w") as fh:
        fh.write("\n".join(tex))
    return counts


# ------------------------------------------------------------------ Fig. 1
def fig1(df: pd.DataFrame):
    # one example curve per class (median-length curve), plus class mean±std
    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True)
    x_axis = np.arange(9601) / 60.0  # elapsed minutes since the 30-minute re-zero
    for ax, cls in zip(axes.ravel(), CLASS_ORDER):
        sub = df[df["type_info"] == cls]
        if len(sub) == 0:
            continue
        # collect curves, pad/truncate to common grid for mean±std
        curves = []
        for xd in sub["xml_data"]:
            c = parse_curve(xd)
            curves.append(c[:9601] if len(c) >= 9601 else
                          np.pad(c, (0, 9601 - len(c)), constant_values=np.nan))
        C = np.vstack(curves)
        med = sub.iloc[np.abs(sub["data_length"] - sub["data_length"].median()).to_numpy().argmin()]
        ex = parse_curve(med["xml_data"])[:9601]
        axes_ref = ax
        axes_ref.plot(x_axis[:len(ex)], ex, lw=0.7, color="tab:blue",
                      label="example (median length)")
        axes_ref.plot(x_axis, np.nanmean(C, 0), lw=1.0, color="tab:red",
                      label="class mean")
        axes_ref.fill_between(x_axis, np.nanmean(C, 0) - np.nanstd(C, 0),
                              np.nanmean(C, 0) + np.nanstd(C, 0),
                              color="tab:red", alpha=0.2, label=r"mean$\pm$std")
        axes_ref.set_title("%s (n=%d)" % (CLASS_EN[cls], len(sub)), fontsize=10)
        axes_ref.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("elapsed time since 30-minute re-zero (min)")
    for ax in axes[:, 0]:
        ax.set_ylabel("displacement (mm)")
    handles, labels_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower right", ncol=3, fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(os.path.join(OUT_DIR, "fig1_examples_per_class.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ temperature profiles
def temperature_profiles(df: pd.DataFrame, max_files: int = 150):
    """Heating-profile stats from a sample of XML files (test split first, then train)."""
    test_files = sorted(os.path.join(DATA_DIR, "test", f) for f in os.listdir(os.path.join(DATA_DIR, "test")) if f.endswith(".xml"))
    train_files = sorted(os.path.join(DATA_DIR, "train", f) for f in os.listdir(os.path.join(DATA_DIR, "train")) if f.endswith(".xml"))
    files = test_files + train_files
    np.random.seed(0)
    if len(files) > max_files:
        files = list(np.random.choice(files, max_files, replace=False))

    stats, profiles = [], []
    for path in files:
        for tag in ["FrontTemperatureData", "BackTemperatureData"]:
            xs, ys = parse_xml_series(path, tag)
            if xs is None or len(xs) < 100:
                continue
            t250 = xs[np.argmax(ys >= 250)] if (ys >= 250).any() else np.nan
            rate_mask = (ys >= 300) & (ys <= 700)
            rate = np.polyfit(xs[rate_mask], ys[rate_mask], 1)[0] if rate_mask.sum() > 10 else np.nan
            stats.append({"file": os.path.basename(path), "furnace": tag[:5],
                          "t_start_C": ys[0], "t_max_C": ys.max(),
                          "time_to_250C_min": t250,
                          "duration_min": xs.max(),
                          "rate_300_700_C_per_min": rate})
            profiles.append((xs, ys))
    s = pd.DataFrame(stats)
    s.to_csv(os.path.join(OUT_DIR, "table1_temperature_profiles.csv"),
             index=False, encoding="utf-8-sig")
    with open(os.path.join(OUT_DIR, "table1_temperature_summary.txt"), "w") as fh:
        fh.write("temperature profiles over %d furnace records from %d XML files\n"
                 % (len(s), len(files)))
        fh.write(s[["t_start_C", "t_max_C", "time_to_250C_min", "duration_min",
                    "rate_300_700_C_per_min"]].describe().to_string())

    # overlay plot of heating profiles
    fig, ax = plt.subplots(figsize=(7, 5))
    for xs, ys in profiles[:60]:
        ax.plot(xs, ys, lw=0.5, alpha=0.4)
    ax.set_xlabel("time (min)")
    ax.set_ylabel("furnace temperature ($^\\circ$C)")
    ax.set_title("Furnace heating profiles (sample of %d)" % len(profiles[:60]))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig1_temperature_profiles.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    df = load_db()
    print("loaded %d rows; split counts: %s" % (len(df), df["split"].value_counts().to_dict()))
    assert set(df["type_info"].unique()) <= set(CLASS_ORDER), "unexpected class label"

    table1(df)
    fig1(df)
    temperature_profiles(df)
    print("E1 outputs written to", OUT_DIR)


if __name__ == "__main__":
    sys.exit(main())
