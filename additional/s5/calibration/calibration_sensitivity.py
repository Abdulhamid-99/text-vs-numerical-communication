"""Check Supplement S4 and reproduce the equal-family calibration sensitivity table.

Usage: python calibration_sensitivity.py /path/to/calibration_json_measurements.zip
Also accepts Supplement_S4.zip, a submission ZIP containing Supplement_S4.zip,
or the extracted measurement directory. Writes the CSV next to this script
unless --output is supplied. Requires Python 3 and NumPy.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


SEED, DRAWS, TIE_PP = 4756211, 20_000, 1e-6
MODELS, TASKS, ENDPOINTS = ("qwen", "llama"), ("qa", "nav"), ("projection", "quantized")
HERE = Path(__file__).resolve().parent


def read_data(read_member):
    manifest = json.loads(read_member("SHA256.json"))

    def checked(name):
        blob = read_member(name)
        if hashlib.sha256(blob).hexdigest() != manifest[name]:
            raise ValueError(f"Source checksum mismatch for {name}")
        return blob

    source = {}
    for model in MODELS:
        for task in TASKS:
            base = f"tables/{model}_calibration_{task}"
            data = checked(f"{base}/observations.csv")
            rows = sorted(csv.DictReader(io.StringIO(data.decode("utf-8"))), key=lambda r: r["family"])
            summary = json.loads(checked(f"{base}/summary.json"))
            full_task = "navigation" if task == "nav" else "qa"
            expected = [f"heldout_{full_task}_{i:05d}" for i in range(64)]
            if [r["family"] for r in rows] != expected or any(int(r["rank"]) != 512 for r in rows):
                raise ValueError(f"Unexpected or incomplete family set or rank in {base}")
            if (summary["heldout_families"], summary["independent_calibration_families"],
                summary["usable_calibration_variants"], summary["excluded_variants"],
                summary["rank"], summary["baseline_only"]) != (64, 32, 64, [], 512, False):
                raise ValueError(f"Incorrect analysis cohort in {base}")
            codec = {"qwen": "int4", "llama": "int8"}[model]
            if summary["coefficient_codec"] != codec or any(r["coefficient_codec"] != codec for r in rows):
                raise ValueError(f"Incorrect coefficient precision in {base}")
            source[model, task] = rows, summary
    return source


def analyze(source):
    output = []
    # The same 64 indices select both fits within every replicate.
    draws = np.random.default_rng(SEED).integers(0, 64, size=(DRAWS, 64))
    for model in MODELS:
        for task in TASKS:
            rows, summary = source[model, task]
            def v(name):
                x = np.array([float(r[name]) for r in rows])
                if np.any(~np.isfinite(x)) or np.any(x < 0):
                    raise ValueError(f"Invalid squared norm in {name}")
                return x
            common = v("common_den")
            if np.any(common <= 0):
                raise ValueError("The common denominator must be positive")
            np.testing.assert_allclose(common, v("canonical_den"), rtol=0, atol=0)
            for endpoint in ENDPOINTS:
                old, new = (v(f"{arm}_{endpoint}") for arm in ("canonical", "generated"))
                s4 = summary["pooled_rse"][endpoint]
                weighted_change = 100 * (new-old).sum() / common.sum()
                # Anchor both component levels, the contrast and its pooled interval
                # to S4 before changing the target statistic.
                for a, num in (("canonical", old), ("generated", new)):
                    np.testing.assert_allclose(100*num.sum()/common.sum(),
                                               s4[a]["rse_common_pct"], rtol=1e-9, atol=1e-9)
                weighted_bs = 100*(new-old)[draws].sum(axis=1)/common[draws].sum(axis=1)
                np.testing.assert_allclose(weighted_change, s4["generated_minus_canonical_pp"], atol=1e-9)
                np.testing.assert_allclose(np.quantile(weighted_bs, [.025, .975]),
                                           s4["descriptive_95ci_pp"], atol=1e-9)
                diffs = 100*(new-old)/common
                interval = np.quantile(diffs[draws].mean(axis=1), [.025, .975])
                q1, median, q3 = np.quantile(diffs, [.25, .5, .75])
                lower, higher = int((diffs < -TIE_PP).sum()), int((diffs > TIE_PP).sum())
                output.append({
                    "model":model, "task":task, "endpoint":endpoint, "n_families":len(diffs),
                    "canonical_family_mean_pct":(100*old/common).mean(),
                    "generated_family_mean_pct":(100*new/common).mean(),
                    "family_mean_delta_pp":diffs.mean(),
                    "family_mean_bootstrap_low_pp":interval[0], "family_mean_bootstrap_high_pp":interval[1],
                    "median_delta_pp":median, "q1_delta_pp":q1, "q3_delta_pp":q3,
                    "min_delta_pp":min(diffs), "max_delta_pp":max(diffs),
                    "families_lower":lower, "families_tied":64-lower-higher, "families_higher":higher,
                    "pooled_delta_pp_for_reference":weighted_change,
                })
    return output


def load_zip(source):
    with ZipFile(source) as bundle:
        for name in ("Supplement_S4.zip", "calibration_json_measurements.zip"):
            if name in bundle.namelist():
                return load_zip(io.BytesIO(bundle.read(name)))
        return read_data(bundle.read)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("s4", type=Path, help="S4 measurement ZIP or extraction directory")
    parser.add_argument("--output", type=Path, default=HERE/"calibration_sensitivity.csv")
    args = parser.parse_args()
    if args.s4.is_dir() and (args.s4 / "SHA256.json").is_file():
        source = read_data(lambda name: (args.s4/name).read_bytes())
    elif args.s4.is_dir():
        source = load_zip(args.s4 / "calibration_json_measurements.zip")
    else:
        source = load_zip(args.s4)
    rows = analyze(source)
    with args.output.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified 256 paired observations, 8 endpoint contrasts and their original pooled intervals. Wrote {args.output.name}.")


if __name__ == "__main__":
    main()
