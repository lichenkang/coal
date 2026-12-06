#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create manuscript-number traceability template for reviewer response."""

import argparse
import csv
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(args.outdir, "manuscript_traceability_template.csv")
    rows = [
        {
            "manuscript_item": "Abstract main result",
            "source_file": "",
            "split_sample_count": "",
            "model_setting": "",
            "seed_aggregation": "",
            "metric_definition": "",
            "statistical_test": "",
            "availability_evidence": "",
            "verified": "",
            "notes": "",
        },
        {
            "manuscript_item": "Table 3",
            "source_file": "",
            "split_sample_count": "",
            "model_setting": "",
            "seed_aggregation": "",
            "metric_definition": "",
            "statistical_test": "",
            "availability_evidence": "",
            "verified": "",
            "notes": "",
        },
        {
            "manuscript_item": "Table 7",
            "source_file": "",
            "split_sample_count": "",
            "model_setting": "",
            "seed_aggregation": "",
            "metric_definition": "",
            "statistical_test": "",
            "availability_evidence": "",
            "verified": "",
            "notes": "",
        },
        {
            "manuscript_item": "Table 8",
            "source_file": "",
            "split_sample_count": "",
            "model_setting": "",
            "seed_aggregation": "",
            "metric_definition": "",
            "statistical_test": "",
            "availability_evidence": "",
            "verified": "",
            "notes": "",
        },
        {
            "manuscript_item": "Human-vs-model comparison",
            "source_file": "",
            "split_sample_count": "",
            "model_setting": "",
            "seed_aggregation": "",
            "metric_definition": "",
            "statistical_test": "",
            "availability_evidence": "",
            "verified": "",
            "notes": "",
        },
        {
            "manuscript_item": "Conclusion claims",
            "source_file": "",
            "split_sample_count": "",
            "model_setting": "",
            "seed_aggregation": "",
            "metric_definition": "",
            "statistical_test": "",
            "availability_evidence": "",
            "verified": "",
            "notes": "",
        },
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("Traceability template written to:", path)


if __name__ == "__main__":
    main()

