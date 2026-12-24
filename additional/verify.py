"""Replay S4 and S5 offline. All generated files stay in a new working directory."""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from packages import ROOT, copy_runtime, read, require, unpack


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def run(folder, script, *args):
    print(f"\nRunning {folder.name}/{script}", flush=True)
    # Some archived checks use assert. Do not inherit PYTHONOPTIMIZE.
    result = subprocess.run([sys.executable, "-E", "-B", "-X", "utf8", script, *map(str, args)],
                            cwd=folder, stdout=subprocess.PIPE, encoding="utf-8")
    if result.returncode:
        print(result.stdout, flush=True)
        result.check_returncode()
    if script == "recompute_tables.py":
        report = json.loads(result.stdout)
        require(len(report["calibration"]) == 4 and report["json"], "Incomplete decoder report")
        print("Verified four calibration comparisons and the constrained decoding table.", flush=True)
    elif script == "check_measurements.py":
        require(set(json.loads(result.stdout)) == {"arguana", "bright", "scifact"},
                "Incomplete encoder report")
        print("Verified both encoder dimensions on 1,392 queries in three datasets.", flush=True)
    else:
        print(result.stdout.rstrip(), flush=True)


def check_state_links(s4):
    """Bind historical responses, packet inputs and analysis tables by family."""
    with ZipFile(ROOT / "state_replay/observations.zip") as file:
        original = list(map(json.loads, file.read("graded_actual.jsonl").splitlines()))
    index = {(r["model"], r["family_id"], r["condition"]): r for r in original}
    require(len(original) == len(index) == 3072, "Incomplete or duplicate original response records")
    require(all(r["execution_status"] == "completed" and r["execution_kind"] == "actual"
                for r in original), "Incomplete original inference")
    totals = Counter()
    for model, fixed in (("qwen", "int4"), ("llama", "int8")):
        table = rows(s4 / "state_measurements" / model / "paired_families.csv")
        by_family = {row["family_id"]: row for row in table}
        require(len(table) == len(by_family) == 128, f"Incorrect {model} family inventory")
        for family, row in by_family.items():
            for condition, key, bits in (("no_comm", "no_message", None),
                                         ("text_generated", "text_success", "text_bits"),
                                         ("pca_generated", fixed + "_high", fixed + "_bits")):
                prior = index[model, family, condition]
                require(prior["task"] == row["task"] and
                        row[key] == str(prior["score_original"]["success"]),
                        f"Historical result differs for {model} {family} {condition}")
                if bits:
                    require(prior["source_status"] == "valid" and prior["wire_bits"] == int(row[bits]),
                            f"Invalid or different original packet for {model} {family} {condition}")
        inputs = s4 / "state_gpu_methods/experiments/state/inputs_v1" / model / "input.json"
        for item in read(inputs)["items"]:
            family = item["family_id"]
            row = by_family[family]
            arm = item["arm"]
            channel = "adaptive" if arm == "adaptive" else item["precision"]
            require(item["packet_sha256"] == row[channel + "_packet_sha256"]
                    and item["wire_bits"] == int(row[channel + "_bits"])
                    and item["cap"] == int(row["cap"]),
                    f"Packet/result mismatch for {model} {family} {arm}")
            if arm == "adaptive":
                require(item["rank"] == int(row["adaptive_rank"]) and item["source"] == row["adaptive_source"],
                        f"Adaptive rank or source differs for {model} {family}")
            totals[arm, item["source"]] += 1
    require(totals == {("matched", "new"): 256, ("adaptive", "new"): 72,
                       ("adaptive", "recorded_pca"): 184, ("canary", "new"): 4},
            f"Unexpected per-arm counts: {totals}")

    for row in rows(s4 / "offline_measurements/pca_families.csv"):
        prior = index[row["model"], row["family_id"], "pca_generated"]
        require(row["task"] == prior["task"]
                and int(row["success"]) == int(prior["score_original"]["success"]),
                "PCA error table uses a different task outcome")
    calibration = s4 / "calibration_json_measurements"
    stages = read(calibration / "provenance.json")["stages"]
    expected = {f"{m}_calibration_{t}" for m in ("qwen", "llama") for t in ("qa", "nav")}
    expected.update(f"qwen_json_{ch}" for ch in ("text", "pca", "raw"))
    require(set(stages) == expected and all(s["status"] == "complete" and s["completed_inputs"] == 64
                                            for s in stages.values()), "Incomplete calibration or JSON run")
    decoding = rows(calibration / "tables/json/observations.csv")
    nav = {family for (m, family, c), r in index.items() if m == "qwen" and c == "text_generated"
           and r["task"] == "private_planned_navigation_v1"}
    keys = {(family, channel, mode) for family in nav for channel in ("text", "raw", "pca")
            for mode in ("free", "constrained")}
    require(len(keys) == len(decoding) == 384
            and keys == {(r["family"], r["channel"], r["mode"]) for r in decoding},
            "Missing or duplicate navigation responses")
    for row in decoding:
        prior = index["qwen", row["family"], row["channel"] + "_generated"]
        require(int(row["packet_bits"]) == prior["wire_bits"], "Decoder input length changed")
        require(all(row[k] in {"0", "1"} for k in ("route", "format", "strict", "abstains", "exact_map"))
                and int(row["strict"]) == int(row["format"]) * int(row["route"]),
                "Incomplete decoder outcome or inconsistent strict score")
        if row["mode"] == "free":
            score = prior["score_original"]
            require(int(row["route"]) == score["success"] and int(row["strict"]) == score["strict_success"]
                    and int(row["format"]) == prior["model_map_strict_format"],
                    "Free decoding result differs from original")
    print("Linked 516 packet inputs, 256 PCA outcomes and 384 decoder records to the original study.",
          flush=True)


def replay(work, refit):
    unpack(work)
    s4 = work / "s4"
    gpu = s4 / "state_gpu_methods"
    copy_runtime(gpu / "code")
    run(gpu, "experiments/state/verify_inputs.py")
    run(s4 / "state_measurements", "verify_state.py")
    run(s4 / "calibration_json_measurements", "recompute_tables.py")
    run(s4 / "offline_measurements", "replay_summaries.py")
    run(s4 / "second_encoder_measurements", "check_measurements.py")
    check_state_links(s4)
    interlat = s4 / "interlat_measurements"
    results = interlat / "experiments/interlat/qa_heldout"
    # The original checker writes two files. Rebuild them on disposable copies.
    observed = rows(results / "episode_measurements.csv")
    intervals = read(results / "intervals.json")
    for filename in ("episode_measurements.csv", "intervals.json"):
        (results / filename).unlink()
    run(interlat, "experiments/interlat/validate_comparison.py")
    require(rows(results / "episode_measurements.csv") == observed, "Interlat episode table changed")
    require(read(results / "intervals.json") == intervals, "Interlat intervals changed")
    run(s4 / "xkv_measurements", "replay_compact.py")
    args = ["--s4", ROOT / "evidence/Supplement_S4.zip"]
    if refit:
        args.append("--refit")
    run(work / "s5", "verify.py", *args)
    print("\nAll S4 and S5 checks passed" + (" including five fresh PCA fits." if refit else "."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="Repeat five PCA fits on CPU with PyTorch.")
    parser.add_argument("--keep", type=Path, help="Retain unpacked files in a new directory.")
    args = parser.parse_args()
    if args.keep is not None:
        folder = args.keep.resolve()
        folder.mkdir(parents=True, exist_ok=False)
        replay(folder, args.refit)
    else:
        with tempfile.TemporaryDirectory(prefix="study-v2-") as folder:
            replay(Path(folder), args.refit)


if __name__ == "__main__":
    main()
