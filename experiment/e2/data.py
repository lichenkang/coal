# -*- coding: utf-8 -*-
"""E2 data: database displacement curves on a common elapsed-time grid.

Database xml_data is the re-zeroed displacement series sampled at 1 Hz.
Every row is interpolated to 961 points at 10-second intervals over 160
minutes. Short records are endpoint-padded, with an observation-mask channel
so their recorded duration remains explicit instead of dropping the curve.
"""
import ast
import os
import re
import sqlite3

import numpy as np

from common import (ROOT, DB_PATH, DATA_DIR, CACHE_PATH, GRID,
                    CLASS_TO_IDX, CLASS_ZH_TO_EN, GLOBAL_SCALE)


def _parse_sample_number(path):
    with open(path, encoding="utf-8", errors="ignore") as fh:
        head = fh.read(8192)
    m = re.search(r"<SampleNumber>(.*?)</SampleNumber>", head)
    return m.group(1).strip() if m else os.path.basename(path)


def _parse_curve(xml_data, row_id):
    try:
        values = np.asarray(ast.literal_eval(xml_data), dtype=np.float64)
    except (SyntaxError, ValueError, TypeError) as exc:
        raise ValueError("Invalid xml_data for database row %s" % row_id) from exc
    if values.ndim != 1 or not len(values):
        raise ValueError("Empty or non-vector xml_data for database row %s" % row_id)
    finite = np.isfinite(values)
    if not finite.any():
        raise ValueError("No finite displacement values for database row %s" % row_id)
    if not finite.all():
        positions = np.arange(len(values))
        values = np.interp(positions, positions[finite], values[finite])
    return values


def _resample_curve(values):
    """Return displacement, per-minute derivative, and observed-data mask."""
    sample_seconds = np.arange(len(GRID), dtype=np.float64) * 10.0
    source_seconds = np.arange(len(values), dtype=np.float64)
    displacement = np.interp(
        sample_seconds, source_seconds, values,
        left=values[0], right=values[-1])
    observed = (sample_seconds <= source_seconds[-1]).astype(np.float32)
    derivative = np.gradient(displacement, GRID[1] - GRID[0])
    derivative[observed == 0] = 0.0
    return np.stack(
        [displacement / GLOBAL_SCALE,
         derivative / GLOBAL_SCALE,
         observed], axis=1).astype(np.float32)


def build_cache():
    """Build a cache containing every labeled database curve."""
    if os.path.exists(CACHE_PATH):
        print("cache exists:", CACHE_PATH)
        return
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    row_count = con.execute(
        "SELECT COUNT(*) FROM recipes_data_mingxi").fetchone()[0]
    cursor = con.execute(
        "SELECT id, type_info, file_name, furnace, data_length, xml_data "
        "FROM recipes_data_mingxi ORDER BY id")
    X, ids, y, groups, cases, splits, furnaces = [], [], [], [], [], [], []
    on_disk = {}
    for split in ("train", "test"):
        split_dir = os.path.join(DATA_DIR, split)
        for filename in os.listdir(split_dir):
            if filename.lower().endswith(".xml"):
                if filename in on_disk:
                    raise ValueError(
                        "XML basename occurs in both official splits: %s" % filename)
                on_disk[filename] = split
    sample_numbers = {}
    for rid, ti, fn, furnace, data_length, xml_data in cursor:
        ti = CLASS_ZH_TO_EN.get(ti, ti)
        if ti not in CLASS_TO_IDX:
            raise ValueError(
                "Unknown ground-truth label %r in database row %s" % (ti, rid))
        if furnace not in ("Front", "Back"):
            raise ValueError(
                "Unexpected furnace value %r in database row %s" % (furnace, rid))
        if xml_data is None or not str(xml_data).strip():
            raise ValueError("Missing xml_data for database row %s" % rid)
        basename = os.path.basename(fn)
        values = _parse_curve(xml_data, rid)
        if len(values) != int(data_length):
            raise ValueError("data_length does not match xml_data for row %s" % rid)
        path = next((os.path.join(DATA_DIR, split, basename)
                     for split in ("train", "test")
                     if os.path.isfile(os.path.join(DATA_DIR, split, basename))), None)
        if basename not in sample_numbers:
            sample_numbers[basename] = (
                _parse_sample_number(path) if path else basename)
        X.append(_resample_curve(values))
        ids.append(rid)
        y.append(CLASS_TO_IDX[ti])
        groups.append(sample_numbers[basename])
        cases.append(basename)
        # The one database record without its XML is retained in train; it has
        # no paired record or official split assignment to leak across.
        splits.append(on_disk.get(basename, "train"))
        furnaces.append(0 if furnace == "Front" else 1)
    con.close()
    if len(X) != row_count or len(set(ids)) != row_count:
        raise RuntimeError(
            "Full-data cache integrity failure: expected %d unique rows, built %d"
            % (row_count, len(set(ids))))
    X = np.stack(X)
    temp_path = CACHE_PATH + ".tmp.npz"
    np.savez_compressed(temp_path, X=X, ids=np.asarray(ids), y=np.asarray(y),
                        groups=np.asarray(groups), cases=np.asarray(cases),
                        splits=np.asarray(splits), furnaces=np.asarray(furnaces))
    os.replace(temp_path, CACHE_PATH)
    print("Cache written: %d/%d database curves; %d cases; %d train, %d test"
          % (len(X), row_count, len(set(cases)),
             int(np.sum(np.asarray(splits) == "train")),
             int(np.sum(np.asarray(splits) == "test"))))


def load_cache():
    with np.load(CACHE_PATH, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    with sqlite3.connect(DB_PATH) as connection:
        expected_ids = np.asarray([
            row[0] for row in connection.execute(
                "SELECT id FROM recipes_data_mingxi ORDER BY id")
        ], dtype=np.int64)
    cached_ids = np.asarray(data["ids"], dtype=np.int64)
    if (len(cached_ids) != len(expected_ids)
            or not np.array_equal(np.sort(cached_ids), expected_ids)):
        raise ValueError(
            "Dataset cache IDs do not exactly match the %d database rows. "
            "Rebuild %s." % (len(expected_ids), CACHE_PATH))
    if data["X"].shape != (len(expected_ids), len(GRID), 3):
        raise ValueError(
            "Dataset cache has an unexpected feature shape: %s"
            % (data["X"].shape,))
    if not np.isfinite(data["X"]).all():
        raise ValueError("Dataset cache contains non-finite curve features")
    if not set(np.unique(data["splits"])) <= {"train", "test"}:
        raise ValueError("Dataset cache has an unassigned or unknown data split")
    if set(np.unique(data["y"])) != set(range(len(CLASS_TO_IDX))):
        raise ValueError("Dataset cache does not contain the complete class set")
    return data


def case_pair_index(d):
    """Group row indices by XML file (one case). Returns (front, back) index
    pairs and singleton row indices (unpaired curves)."""
    from collections import defaultdict
    by = defaultdict(dict)
    for i, (c, f) in enumerate(zip(d["cases"], d["furnaces"])):
        by[c][int(f)] = i
    pairs, singles = [], []
    for c, d2 in by.items():
        if 0 in d2 and 1 in d2:
            pairs.append((d2[0], d2[1]))
        else:
            singles.extend(d2.values())
    return pairs, singles
