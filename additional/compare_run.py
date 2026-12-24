"""Compare a separately run model study with the published v2 measurements."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from packages import digest, read, require, unpack


def compare_files(directory, reference, names):
    for name in names:
        actual = directory / name
        expected = reference / name
        if name.endswith(".csv"):
            with actual.open(encoding="utf8", newline="") as a, expected.open(encoding="utf8", newline="") as b:
                match = list(csv.reader(a)) == list(csv.reader(b))
        elif name.endswith(".json"):
            match = read(actual) == read(expected)
        else:
            match = actual.read_bytes() == expected.read_bytes()
        require(match, f"Results differ in {actual}")


def compare_state(run, source):
    for model, count in (("qwen", 128), ("llama", 200)):
        path = run / "experiments/state/outputs_v1" / model
        for stage, size in (("canary", 2), ("main", count)):
            report = read(path / (stage + "_status.json"))
            require(report["model"] == model and report["status"] == "completed"
                    and report["requested"] == report["completed"] == size, f"Incomplete {model} {stage}")
        compare_files(path, source / "state_measurements" / model,
                      ["summary.json", "paired_families.csv", "paired_contrasts.json"])
    print("All four controls and 328 interventions completed. Both family tables and all paired summaries match.")


def compare_interlat(run, source):
    path = run / "experiments/interlat"
    reference = source / "interlat_measurements/experiments/interlat"
    names = ["summary.json", "oracle_summary.json", "intervals.json", "episode_measurements.csv",
             "scores.json", "oracle_scores.json"]
    compare_files(path / "qa_heldout", reference / "qa_heldout", names)
    for suffix in ("text", "latent"):
        sender = Path("qa_heldout/sender")
        packets = {p.name for p in (reference / sender).glob("*." + suffix)}
        require(len(packets) == 128 and packets == {p.name for p in (path / sender).glob("*." + suffix)},
                f"Missing or unexpected {suffix} packets")
        compare_files(path / sender, reference / sender, sorted(packets))
    print("Interlat matched on both channels, all 256 sender packets, the scores and the oracle diagnostic.")


def compare_c2c(run, source):
    compare_files(run / "experiments/interlat", source / "interlat_measurements/experiments/interlat",
                  ["c2c_smoke/result.json"])
    print("C2C projector compatibility result matched. This is a component check.")


def compare_xkv(run, source):
    folder = run / "experiments/baseline_coverage/results"
    reference = source / "xkv_measurements"
    status = read(folder / "status.json")
    require(status["status"] == "completed" and status["complete"] == status["expected"] == 64,
            "Incomplete XKV run")
    compare_files(folder, reference, ["summary.json"])
    with (reference / "family_records.jsonl").open(encoding="utf8") as f:
        records = [json.loads(line) for line in f]
    require(len({r["id"] for r in records}) == len(records) == 64, "Invalid XKV reference")
    for row in records:
        family = row["id"]
        observed = read(folder / "families" / (family + ".json"))
        require(observed["id"] == family and observed["binding"] == status["binding"], f"Wrong run for {family}")
        cases = observed["conditions"]
        for control in ("no_message", "canonical_text"):
            require(cases[control]["text"] == row[control + "_answer"], f"Changed {control} for {family}")
        for variant in ("original", "alternate"):
            expected = row[variant]
            actual = cases[variant]
            require(expected["intact_receiver_cache_match"] and actual["matches_intact_cache"]
                    and actual["sender"]["output_ids"] == expected["text_sender_ids"],
                    f"Sender or cache changed for {family} {variant}")
            for channel in ("text", "numerical"):
                wire = expected[channel + "_packet"]
                packet = (folder / "packets" / wire["name"]).read_bytes()
                match = (actual[channel + "_wire"] == wire and len(packet) == wire["bytes"]
                         and digest(packet) == wire["sha256"]
                         and actual[channel]["text"] == expected[channel + "_answer"]
                         and actual[channel]["output_ids"] == expected[channel + "_response_ids"])
                require(match, f"Changed {channel} result for {family} {variant}")
    print("XKV matched on 64 families, 128 cache checks, all 256 text and numerical packets and both controls.")


if __name__ == "__main__":
    tasks = {"state": compare_state, "interlat": compare_interlat, "c2c": compare_c2c, "xkv": compare_xkv}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=tasks)
    parser.add_argument("run", type=Path, help="Run directory prepared with prepare_run.py")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="compare-study-") as d:
        unpack(Path(d))
        tasks[args.study](args.run.resolve(), Path(d) / "s4")
