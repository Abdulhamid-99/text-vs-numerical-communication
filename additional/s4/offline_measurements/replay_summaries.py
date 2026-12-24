"""Recompute the group summaries from the standalone measurement tables."""

import argparse
import csv
import math
import tempfile
from pathlib import Path

from analyze import HERE, checked, save_csv, strata_summary, summarize_pca


def load_rows(path, integer=(), floating=()):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for field in integer:
            row[field] = int(row[field])
        for field in floating:
            row[field] = float(row[field])
            checked(math.isfinite(row[field]), f"Nonfinite {field} in {path.name}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE)
    args = parser.parse_args()
    data = args.data
    families = load_rows(data/"pca_families.csv", ("success",), ("rse_pct",))
    queries = load_rows(data/"retrieval_queries.csv", ("component","word_count","full_bytes","sign_bytes","text_bytes"),
                        ("idf","coverage","sign_ndcg","text_ndcg"))
    dev = load_rows(data/"retrieval_development_features.csv", ("word_count",), ("idf","coverage"))
    checked(len(families) == 256 and len(queries) == 1392 and len(dev) == 412, "Missing observations")
    checked(len({(r["model"],r["task"],r["family_id"]) for r in families}) == 256, "Repeated PCA families")
    checked(len({(r["dataset"],r["query_id"]) for r in queries}) == 1392, "Repeated queries")
    pca = summarize_pca(families)
    strata, interactions = strata_summary(queries,dev)
    with tempfile.TemporaryDirectory() as d:
        for name, rows in [("pca_summary.csv",pca),("retrieval_strata.csv",strata),
                           ("retrieval_interactions.csv",interactions)]:
            temp = Path(d)/name
            save_csv(temp,rows)
            checked(temp.read_bytes() == (data/name).read_bytes(), f"Computed summary differs: {name}")
            print(f"{name} reproduced ({len(rows)} rows)")


if __name__ == "__main__":
    main()
