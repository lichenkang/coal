#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Re-split data/train and data/test, stratified ~8:2 per class.

Motivation: the original temporal split (E1 Tab.1) leaves Zigzag, Smooth
sloping, Zigzag-mountain mixed and Invalid with ZERO test curves. Per
design.md §2.1.1 the unit of splitting is one test case (Front+Back of one
XML file, strictly one coal SampleNumber), so this script:

1. groups DB rows by file_name (one XML = one case; tijiaoshijian is NOT
   usable for pairing -- it differs between the Front and Back rows of the
   same file in 1433/2282 cases);
2. parses SampleNumber from each XML and groups cases by SampleNumber;
3. assigns each SampleNumber to train/test with per-class stratification
   (~8:2, seed fixed), guaranteeing every class appears in both splits;
4. moves the XML files accordingly.

Unlabelled test XMLs (no DB row, formerly the extra /test files) are moved
to data/train as unlabelled data for dual-furnace contrastive pre-training
(design.md §3.2 stage 1 explicitly allows unlabelled curves).

Run from repo root:  python experiment/make_split.py
"""
import os
import re
import shutil
import sqlite3
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(ROOT, "database.db")
TRAIN_DIR = os.path.join(ROOT, "data", "train")
TEST_DIR = os.path.join(ROOT, "data", "test")
SEED = 42
TEST_FRAC = 0.2

CLASS_ORDER = ["之字型", "山型", "山之混合型", "平滑下降型", "微波型",
               "波形", "平滑斜降型", "之山混合型", "无效数据"]


def parse_sample_number(path):
    with open(path, encoding="utf-8", errors="ignore") as fh:
        head = fh.read(8192)
    m = re.search(r"<SampleNumber>(.*?)</SampleNumber>", head)
    return m.group(1).strip() if m else os.path.basename(path)


def main():
    con = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT type_info, file_name, furnace FROM recipes_data_mingxi", con)
    con.close()
    df["base"] = df["file_name"].map(os.path.basename)

    on_disk = {}
    for split, d in (("train", TRAIN_DIR), ("test", TEST_DIR)):
        for f in os.listdir(d):
            if f.endswith(".xml"):
                on_disk[f] = split
    df["cur_split"] = df["base"].map(on_disk).fillna("missing")

    # ---- case = one XML file; case label = Front row label (fall back to the
    # single row for unpaired files); disagreement noted for Tab.1 / E1
    cases = {}
    for base, sub in df.groupby("base"):
        if sub["cur_split"].iloc[0] == "missing":
            continue
        front = sub[sub["furnace"] == "Front"]
        lab = (front["type_info"].iloc[0] if len(front) else sub["type_info"].iloc[0])
        cases[base] = {"label": lab,
                       "disagree": sub["type_info"].nunique() > 1}

    # ---- SampleNumber per file (XML head parse) and group cases by it
    sn_of = {}
    for base in cases:
        for split in ("train", "test"):
            p = os.path.join(ROOT, "data", split, base)
            if os.path.exists(p):
                sn_of[base] = parse_sample_number(p)
                break
    by_sn = defaultdict(list)
    for base, lab in cases.items():
        by_sn[sn_of[base]].append(base)
    # a SampleNumber spanning multiple current splits is forced into one below

    # ---- per-class stratified split of SampleNumbers, ~8:2
    rng = np.random.default_rng(SEED)
    sn_label = {sn: Counter(cases[b]["label"] for b in bases).most_common(1)[0][0]
                for sn, bases in by_sn.items()}
    assignment = {}   # base -> new split
    report = []
    for cls in CLASS_ORDER:
        sns = [sn for sn, l in sn_label.items() if l == cls]
        rng.shuffle(sns)
        n_test = max(1, int(round(len(sns) * TEST_FRAC))) if len(sns) >= 5 else 1
        test_set = set(sns[:n_test])
        n_moved_test = n_moved_train = 0
        for sn in sns:
            target = "test" if sn in test_set else "train"
            for b in by_sn[sn]:
                assignment[b] = target
                cur = on_disk[b]
                if cur != target:
                    src = os.path.join(ROOT, "data", cur, b)
                    dst = os.path.join(ROOT, "data", target, b)
                    shutil.move(src, dst)
                    n_moved_test += (target == "test")
                    n_moved_train += (target == "train")
        report.append({"class": cls, "n_cases": len(sns),
                       "n_test_cases": len(test_set),
                       "test_frac": len(test_set) / max(len(sns), 1),
                       "moved_to_test": n_moved_test, "moved_to_train": n_moved_train})

    # ---- unlabelled XMLs (no DB row): keep in train as unlabelled pretrain data
    labeled = set(cases)
    n_unlab = {"train": 0, "test": 0}
    for base, cur in list(on_disk.items()):
        if base not in labeled:
            if cur == "test":
                shutil.move(os.path.join(TEST_DIR, base), os.path.join(TRAIN_DIR, base))
                n_unlab["test"] += 1
            else:
                n_unlab["train"] += 1

    # ---- report
    rep = pd.DataFrame(report)
    rep.to_csv(os.path.join(ROOT, "experiment", "e1_output", "resplit_report.csv"),
               index=False, encoding="utf-8-sig")
    print(rep.to_string(index=False))
    print("unlabelled kept in train: %d (moved from test: %d)"
          % (n_unlab["train"], n_unlab["test"]))

    # per-class curve counts after the move
    rows = []
    for cls in CLASS_ORDER:
        sub = df[df["type_info"] == cls]
        r = {"class": cls}
        for split, d in (("train", TRAIN_DIR), ("test", TEST_DIR)):
            bases = set(os.listdir(d))
            r[split] = int(sub["base"].isin(bases).sum())
        rows.append(r)
    counts = pd.DataFrame(rows)
    counts.to_csv(os.path.join(ROOT, "experiment", "e1_output",
                               "resplit_class_counts.csv"),
                  index=False, encoding="utf-8-sig")
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
