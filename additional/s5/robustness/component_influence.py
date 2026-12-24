"""Retrospective component-deletion diagnostic on archived held-out query scores.

Standard library only. The default inputs and reference CSVs sit beside this script.
Run with --verify for a read-only, byte-for-byte replay of both result tables.
"""

import argparse
import csv
import hashlib
import io
import math
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE_SHA = "34c21b782f205f82492f50bcb0b0333a51166936076aaf4225b12347e39eb345"
INVENTORY = {"arguana": (989, 122), "bright": (103, 100), "scifact": (300, 247)}
CHANNELS = {
    "BGE_384": ("bge_ndcg384_sign", "bge_ndcg384_text"),
    "static_256": ("ndcg256_sign", "ndcg256_text"),
    "static_384": ("ndcg384_sign", "ndcg384_text"),
}
CHANGE = "static_384_minus_BGE_384"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(path):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == SOURCE_SHA,
            "Input changed from submitted Supplement S4 measurements.csv")
    grouped = {key: {} for key in INVENTORY}
    for row in csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")):
        domain, q, g = row["domain"], int(row["row"]), int(row["component"])
        require(domain in grouped and q not in grouped[domain], "Unknown domain or duplicate query")
        require(int(row["sign256_bytes"]) == 40 and int(row["sign384_bytes"]) == 56
                and 8 <= int(row["text_bytes"]) <= 64, "Unexpected complete packet size")
        effects = {}
        for k, (s, t) in CHANNELS.items():
            sign, text = float(row[s]), float(row[t])
            require(0 <= sign <= 1 and 0 <= text <= 1, "Missing or invalid query NDCG@10")
            effects[k] = sign - text
        effects[CHANGE] = effects["static_384"] - effects["BGE_384"]
        grouped[domain][q] = (g, effects)
    for d, (n, c) in INVENTORY.items():
        require(set(grouped[d]) == set(range(n)), f"{d}: incomplete set of queries")
        require({g for g, _ in grouped[d].values()} == set(range(c)), f"{d}: incomplete components")
    return grouped


def analyze(domains):
    summary, deletions = [], []
    for domain, rows in domains.items():
        n, c = INVENTORY[domain]
        for contrast in (*CHANNELS, CHANGE):
            groups = defaultdict(list)
            for g, vals in rows.values():
                groups[g].append(vals[contrast])
            total = math.fsum(v for group in groups.values() for v in group)
            full = total / n
            cell = []
            for g in sorted(groups):
                removed = groups[g]
                retained = n - len(removed)
                # Query weighting, including when components have unequal size.
                val = (total - math.fsum(removed)) / retained
                # Cross-check via literal exclusion of all rows of component g.
                brute = math.fsum(v[contrast] for k, v in rows.values() if k != g) / retained
                require(math.isclose(val, brute, rel_tol=0, abs_tol=1e-13), "Delete-group mismatch")
                cell.append(dict(dataset=domain, contrast=contrast, omitted_component=g,
                                 omitted_queries=len(removed), retained_queries=retained,
                                 retained_effect=val, change_from_full=val-full))
            lo = min(cell, key=lambda r: r["retained_effect"])
            hi = max(cell, key=lambda r: r["retained_effect"])
            largest = max(abs(r["change_from_full"]) for r in cell)
            summary.append(dict(dataset=domain, contrast=contrast, queries=n, components=c,
                                full_effect=full, delete_min=lo["retained_effect"],
                                min_component=lo["omitted_component"], min_omitted_queries=lo["omitted_queries"],
                                delete_max=hi["retained_effect"], max_component=hi["omitted_component"],
                                max_omitted_queries=hi["omitted_queries"], max_absolute_change=largest,
                                positive_deletions=sum(r["retained_effect"] > 0 for r in cell),
                                zero_deletions=sum(r["retained_effect"] == 0 for r in cell),
                                negative_deletions=sum(r["retained_effect"] < 0 for r in cell)))
            deletions.extend(cell)
    return {"component_influence_summary.csv": summary, "component_deletions.csv": deletions}


def render(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".12f") if isinstance(v, float) else v for k, v in row.items()})
    return buf.getvalue().encode("utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=HERE / "measurements.csv")
    p.add_argument("--output-dir", type=Path, default=HERE)
    p.add_argument("--verify", action="store_true", help="Compare against existing outputs without writing.")
    args = p.parse_args()
    tables = analyze(load(args.input))
    if not args.verify:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        output = args.output_dir / name
        expected = render(rows)
        if args.verify:
            require(output.read_bytes() == expected, f"Replay differs for {name}")
        else:
            output.write_bytes(expected)
        print(f"{name}: {len(rows)} rows; SHA-256 {hashlib.sha256(expected).hexdigest()}")


if __name__ == "__main__":
    main()
