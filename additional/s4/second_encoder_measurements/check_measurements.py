"""Verify the public R1.8 measurements without datasets, checkpoints, or private files.

Requires Python 3 and NumPy. Run beside measurements.csv and summary.json, or
pass --directory PATH. A mismatch or an incomplete measurement table exits nonzero.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


INVENTORY = {"arguana": (989, 122), "bright": (103, 100), "scifact": (300, 247)}
DIMENSIONS = (256, 384)
SEED = 1357913
DRAWS = 20000
COLUMNS = ("domain", "row", "component", "text_bytes", "sign256_bytes", "sign384_bytes",
           "ndcg256_sign", "ndcg256_text", "ndcg384_sign", "ndcg384_text",
           "bge_ndcg384_sign", "bge_ndcg384_text")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile_interval(delta, component, clusters):
    sums = np.bincount(component, weights=delta, minlength=clusters)
    sizes = np.bincount(component, minlength=clusters)
    rng = np.random.default_rng(SEED)
    estimates = []
    for _ in range(DRAWS // 250):
        sample = rng.integers(clusters, size=(250, clusters))
        estimates.extend(sums[sample].sum(axis=1) / sizes[sample].sum(axis=1))
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def compute(rows, queries, clusters):
    require(len(rows) == queries and [int(row["row"]) for row in rows] == list(range(queries)),
            "Incomplete or unordered query records")
    component = np.array([int(row["component"]) for row in rows])
    require(set(component) == set(range(clusters)), "Incorrect component coverage")
    text_bytes = np.array([int(row["text_bytes"]) for row in rows])
    require(((text_bytes >= 8) & (text_bytes <= 64)).all(), "Text packet outside byte ceiling")
    result = {}
    for dim in DIMENSIONS:
        sign_bytes = [int(row[f"sign{dim}_bytes"]) for row in rows]
        require(all(size == 8 + dim // 8 for size in sign_bytes), "Invalid numerical packet size")
        sign = np.array([float(row[f"ndcg{dim}_sign"]) for row in rows])
        text = np.array([float(row[f"ndcg{dim}_text"]) for row in rows])
        for channel in (sign, text):
            require(np.isfinite(channel).all() and ((channel >= 0) & (channel <= 1)).all(),
                    "NDCG must be finite and in [0,1]")
        delta = sign - text
        result[str(dim)] = {
            "mean_sign_ndcg10": float(sign.mean()), "mean_text_ndcg10": float(text.mean()),
            "mean_sign_bytes": float(np.mean(sign_bytes)), "mean_text_bytes": float(text_bytes.mean()),
            "mean_paired_difference": float(delta.mean()),
            "component_bootstrap_ci95": percentile_interval(delta, component, clusters),
        }
    return result


def matched_encoder_difference(rows, clusters):
    """Compare two sign-minus-text effects within the same query at 384 dimensions."""
    component = np.asarray([int(r["component"]) for r in rows])
    pairs = []
    for prefix in ("", "bge_"):
        sign = np.array([float(r[f"{prefix}ndcg384_sign"]) for r in rows])
        text = np.array([float(r[f"{prefix}ndcg384_text"]) for r in rows])
        for values in [sign, text]:
            require(np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all(),
                    "Invalid matched-encoder value")
        pairs.append(sign - text)
    differences = pairs[0] - pairs[1]
    return {"static_sign_minus_text": float(pairs[0].mean()), "bge_sign_minus_text": float(pairs[1].mean()),
            "static_minus_bge_paired_contrast": float(differences.mean()),
            "component_bootstrap_ci95": percentile_interval(differences, component, clusters)}


def match_values(recomputed, reported, where):
    require(recomputed.keys() == reported.keys(), f"{where}: missing measure")
    for key, value in recomputed.items():
        require(np.shape(value) == np.shape(reported[key]) and
                np.allclose(value, reported[key], rtol=0, atol=1e-12, equal_nan=False),
                f"{where}: {key} disagrees")


def check(directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    csv_path = directory / "measurements.csv"
    require(digest(csv_path) == summary["measurements_sha256"], "CSV SHA-256 mismatch")
    require(summary["format_version"] == 2 and summary["budget_bytes"] == 64
            and summary["bootstrap"] == {"replicates": DRAWS, "seed": SEED, "unit": "component"},
            "Unexpected protocol")
    require(set(summary["domains"]) == set(INVENTORY), "Unexpected domains")
    with csv_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(tuple(reader.fieldnames or ()) == COLUMNS, "Unexpected CSV columns")
        rows = list(reader)
    require(all(set(r) == set(COLUMNS) and None not in r.values() for r in rows), "Malformed row")
    require(set(r["domain"] for r in rows) == set(INVENTORY), "Unexpected CSV domains")
    output = {}
    for domain, (count, clusters) in INVENTORY.items():
        domain_rows = [r for r in rows if r["domain"] == domain]
        actual = compute(domain_rows, count, clusters)
        expected = summary["domains"][domain]
        require(expected["queries"] == count and expected["components"] == clusters,
                f"{domain} inventory disagrees")
        require(set(expected["dimensions"]) == set(actual), f"{domain} dimensions disagree")
        for dim, measures in actual.items():
            match_values(measures, expected["dimensions"][dim], f"{domain}/{dim}")
        matched = matched_encoder_difference(domain_rows, clusters)
        match_values(matched, expected["matched_encoder_difference_384"], f"{domain}/matched-encoder")
        output[domain] = {"dimensions": actual, "matched_encoder_difference_384": matched}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    print(json.dumps(check(args.directory), indent=2, allow_nan=False))
