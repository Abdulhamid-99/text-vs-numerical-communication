"""Offline replay of the round 2 analyses from this supplement.

Run after extraction: python verify.py
Optional: --s4 /path/to/Supplement_S4.zip (also accepts Supplements_S1-S4.zip).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_supply(s4file):
    provenance = json.loads((ROOT / "s4_inputs.json").read_bytes())
    bytes_s4 = s4file.read_bytes()
    with ZipFile(io.BytesIO(bytes_s4)) as outer:
        if "Supplement_S4.zip" in outer.namelist():
            bytes_s4 = outer.read("Supplement_S4.zip")
    require(sha(bytes_s4) in (provenance["s4_sha256"], provenance["public_s4_sha256"]),
            "S4 digest differs from both the archived and public versions")
    for item in provenance["inputs"]:
        current = bytes_s4
        for name in item["member_chain"]:
            with ZipFile(io.BytesIO(current)) as nested:
                current = nested.read(name)
        require(sha(current) == item["sha256"] and current == (ROOT / item["file"]).read_bytes(),
                f"S4 differs for {item['file']}")
    print("All four S4-derived inputs match the supplied S4 byte for byte.", flush=True)


def check_manifest():
    manifest = json.loads((ROOT / "SHA256.json").read_bytes())
    for member, expected in manifest.items():
        require(sha((ROOT/member).read_bytes()) == expected, f"Unexpected or missing file: {member}")
    print(f"SHA-256 verified for {len(manifest)} bundled files.", flush=True)


def run(script, args, directory):
    subprocess.run([sys.executable, "-B", str(ROOT / script), *map(str, args)], cwd=directory, check=True)


def check_csv(observed, reference, exact=True, tolerance=1e-10):
    if observed.read_bytes() == reference.read_bytes():
        return True
    require(not exact, f"Byte-for-byte replay failed for {observed.name}")
    def load(path):
        with path.open(encoding="utf-8", newline="") as file:
            return list(csv.reader(file))
    a, b = load(observed), load(reference)
    require(len(a) == len(b) and a[0] == b[0], f"Different CSV dimensions or headers in {observed.name}")
    for i, (row, ref) in enumerate(zip(a[1:], b[1:]), 2):
        require(len(row) == len(ref), f"Missing data at row {i} of {observed.name}")
        for x, y in zip(row, ref):
            if x != y:
                try:
                    equal = math.isclose(float(x), float(y), rel_tol=0, abs_tol=tolerance)
                except ValueError:
                    equal = False
                require(equal, f"Replayed cell differs at row {i} of {observed.name}")
    return False


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_fit(folder, reference=None):
    """Independently pool per-family squared errors and compare with all five fits."""
    rows = read_rows(folder/"per_family.csv")
    fits = json.loads((folder/"summary.json").read_bytes())["fits"]
    refrows = read_rows(ROOT/"fit_sensitivity"/"full_reference.csv")
    family_ref = {r["family"]:r for r in refrows}
    by_name = ("full32", *("omit_block_"+str(i) for i in range(1,5)))
    require(len(rows)==320 and len(refrows)==len(family_ref)==64 and set(fits)==set(by_name),
            "Unexpected number of fit conditions or family observations")
    if reference is not None:
        other = {(r["fit"],r["family"]):r for r in read_rows(reference/"per_family.csv")}
        ref_fits = json.loads((reference/"summary.json").read_bytes())["fits"]
    for i, name in enumerate(by_name):
        group = [r for r in rows if r["fit"]==name]
        obj = fits[name]
        require(len(group)==64 and {r["family"] for r in group}==set(family_ref),
                f"Duplicate or missing held-out family in {name}")
        expected_omit=[] if not i else [f"calibration_qa_{k:05d}" for k in range(8*(i-1), 8*i)]
        require(obj["families"]==(32 if not i else 24) and obj["omitted_families"]==expected_omit
                and obj["numerical_rank"]>=512 and obj["singular_value_512"]>obj["rank_tolerance"],
                f"Calibration roster or numerical rank differs in {name}")
        for r in group:
            previous = family_ref[r["family"]]
            require(all(int(r[k])==int(previous[k]) for k in ("token_rows","wire_bits"))
                    and math.isclose(float(r["common_den"]),float(previous["common_den"]),rel_tol=1e-12),
                    "Held-out family denominator or packet dimensions differ from S4")
            if not i:
                for k in ("projection","quantized"):
                    require(math.isclose(float(r[k+"_sse"]),float(previous["canonical_"+k]),
                                         rel_tol=(2e-6 if k=="projection" else 2e-5)),
                            "Full calibration refit differs from S4")
            if reference is not None:
                a=other[r["fit"],r["family"]]
                for k in ("projection_sse","quantized_sse","common_den"):
                    require(math.isclose(float(r[k]),float(a[k]),rel_tol=(2e-5 if k=="quantized_sse" else 2e-6),
                                         abs_tol=1e-10), f"Recalculated error differs at {name}/{r['family']}/{k}")
        denominator=math.fsum(float(r["common_den"]) for r in group)
        require(math.isclose(denominator,obj["common_den"],rel_tol=1e-12)
                and sum(int(r["token_rows"]) for r in group)==obj["heldout_token_rows"],
                f"Denominator or held-out token count differs for {name}")
        for k in ("projection","quantized"):
            total=math.fsum(float(r[k+"_sse"]) for r in group)
            level=100*total/denominator
            delta=level-fits["full32"][k+"_rse_pct"]
            require(math.isclose(total,obj[k+"_sse"],rel_tol=1e-12)
                    and math.isclose(level,obj[k+"_rse_pct"],abs_tol=1e-10,rel_tol=0)
                    and math.isclose(delta,obj[k+"_minus_full_pp"],abs_tol=1e-10,rel_tol=0),
                    f"Recomputed pooled {k} result differs for {name}")
            if reference is not None:
                require(round(level,3)==round(ref_fits[name][k+"_rse_pct"],3),
                        f"Refit does not match the bundled {name} {k} result to 0.001 percentage points")
    return rows


def replay(refit):
    with tempfile.TemporaryDirectory(prefix="s5-replay-") as work:
        temp = Path(work)
        sec = ROOT / "precision"
        out = temp / "precision_results.json"
        run("precision/compare_precision.py", ["--input", sec/"state_measurements.zip", "--output", out], temp)
        require(out.read_bytes() == (sec / out.name).read_bytes(), "Precision results changed")
        r = json.loads(out.read_bytes())
        require([len(r[k]) for k in ("original_budgets","common_task_caps","same_family_cross_model_admission")]
                == [8,8,8], "Incomplete precision replay")
        print("Precision verified for 8 original contrasts, 8 common-cap cells and 8 paired admission comparisons.", flush=True)
        sec = ROOT / "calibration"
        out = temp / "calibration_sensitivity.csv"
        run("calibration/calibration_sensitivity.py", [sec/"calibration_json_measurements.zip", "--output", out], temp)
        same = check_csv(out, sec/out.name, exact=False)
        print("Calibration CSV reproduced " + ("byte for byte." if same else "within 1e-10 absolute tolerance."), flush=True)
        sec = ROOT / "robustness"
        run("robustness/component_influence.py", ["--input", sec/"measurements.csv", "--output-dir", temp], temp)
        for name in ("component_influence_summary.csv", "component_deletions.csv"):
            check_csv(temp/name, sec/name)
        print("All 12 retrieval contrasts and 1,876 component deletions reproduced byte for byte.", flush=True)
        sec = ROOT / "fit_sensitivity"
        check_fit(sec/"results")
        print("Pooled projection and int8 error verified for all 5 fits from 320 paired family rows.", flush=True)
        if refit:
            fresh=temp/"refit"
            run("fit_sensitivity/refit.py", ["--out", fresh], temp)
            check_fit(fresh,reference=sec/"results")
            exact=(fresh/"per_family.csv").read_bytes()==(sec/"results"/"per_family.csv").read_bytes()
            print("Fresh five-fit computation passed. Per-family CSV " + ("matches byte for byte." if exact else "matches the documented numerical tolerances."), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--s4", type=Path, help="Optionally compare the included inputs with the submitted S4 or S1-S4 ZIP.")
    p.add_argument("--refit", action="store_true", help="Repeat the five CPU PCA fits from the bundled state arrays; requires PyTorch.")
    args = p.parse_args()
    check_manifest()
    if args.s4 is not None:
        check_supply(args.s4)
    replay(args.refit)
    print("Supplement S5 replay passed.")


if __name__ == "__main__":
    main()
