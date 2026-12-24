"""Rebuild S4 role inputs from the released packets and score constrained navigation."""
import argparse
import csv
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

from packages import HERE, ROOT, digest, read, require

STATE = ROOT / "state_transfer"
MEASURED = HERE / "s4/calibration_json_measurements"
PACKET_ARCHIVE = "121cc22a182680f9af3fdc6525933087de4cc97c8b71ca461232419bc532e187"
# These three digests identify the original full channel manifests. Each is a
# provenance field in the worker input, whose complete hash is pinned in S4.
PARENT_MANIFESTS = {
    "text": "aacce8a660a470e68e77daafb9841252960f99d9ee688730eac78531a9c0278e",
    "raw": "250691b85a7eaa6b77b04f6a2debdf2308c7129a254b3e91cffa2dc035adc58f",
    "pca": "fd5eaabc642ac8f76b180ea107e22045813d2e3e7661e122e4f62980c29d0630",
}
sys.path[:0] = [str(STATE / "runtime/thesis_study"), str(STATE / "runtime/src")]
from private_tasks import NAV_TASK, QA_TASK, agent_view


def indexed(rows, key, count):
    mapped = {item[key]: item for item in rows}
    require(len(mapped) == len(rows) == count, f"Missing or repeated {key}")
    return mapped


def stage_locks():
    provenance = read(MEASURED / "provenance.json")
    return {k: v["lock"] for k, v in provenance["stages"].items()}


def save_input(target, payload, expected):
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
    require(digest(data) == expected, f"Input differs from S4 for {target.name}")
    target.mkdir(parents=True, exist_ok=True)
    with (target / "input.json").open("xb") as stream:
        stream.write(data)


def prepare(run, records):
    base = run / "experiments/calibration_json"
    require((base / "gpu_stage.py").is_file(), "First run prepare_run.py calibration")
    dest = base / "inputs"
    require(not dest.exists(), "Choose a fresh run directory")
    locks = stage_locks()
    role_views = read(STATE / "frozen/heldout/private_B_views.json")["items"]
    views = indexed([r for r in role_views if r["task"] == NAV_TASK], "family_id", 64)
    data = records.read_bytes()
    require(digest(data) == PACKET_ARCHIVE, "Unexpected experiment-records.zip digest")
    with ZipFile(ROOT / "state_replay/observations.zip") as z:
        rows = list(csv.DictReader(io.StringIO(z.read("packet_index.csv").decode("utf-8"))))
    index = indexed(rows, "receiver_record_id", 2816)
    with ZipFile(io.BytesIO(data)) as archive:
        for channel, parent_hash in PARENT_MANIFESTS.items():
            condition = channel + "_generated"
            target = dest / ("json_" + channel)
            (target / "packets").mkdir(parents=True)
            items = []
            for fid in sorted(views):
                key = f"qwen_{fid}_{condition}"
                name = f"packets/{fid}_{condition}.bin"
                packet = archive.read(f"heldout_v3/qwen_{channel}_input/{name}")
                row = index[key]
                require(digest(packet) == row["sha256"] and len(packet) == int(row["bytes"]),
                        f"Wrong packet for {key}")
                (target / name).write_bytes(packet)
                items.append({"id": key, "condition": condition, "family_id": fid, "task": NAV_TASK,
                              "view": views[fid]["view"], "source_status": "valid",
                              "packet": {"file": name, "sha256": row["sha256"], "wire_bits": len(packet) * 8}})
            save_input(target, {"channel": channel, "model": "qwen", "items": items,
                                "source_sha256": parent_hash}, locks["qwen_json_" + channel]["input"])
    calibration = STATE / "frozen/development/calibration.json"
    for task, label in ((QA_TASK, "qa"), (NAV_TASK, "nav")):
        families = [r for r in read(calibration)["families"] if r["task"] == task]
        indexed(families, "family_id", 32)
        items = []
        for family in families:
            require(family["split"] == "calibration", "Unexpected split")
            for variant in ("original", "alternate"):
                fid = family["family_id"]
                items.append({"id": f"{fid}_{variant}", "task": task, "family_id": fid,
                              "variant": variant, "view": agent_view(family["episodes"][variant], "A")})
        name = "calibration_" + label
        expected = locks["llama_" + name]["input"]
        require(locks["qwen_" + name]["input"] == expected, "Different calibration inputs")
        save_input(dest / name, {"items": items, "source_sha256": digest(calibration.read_bytes())}, expected)
    print("All 192 packet inputs and 128 calibration views match the seven S4 stage input hashes.")


def load_outputs(base, channel):
    stage = "qwen_json_" + channel
    folder = base / "outputs" / stage
    lock = stage_locks()[stage]
    require(read(folder / "lock.json") == lock, f"Wrong run binding for {stage}")
    status = read(folder / "status.json")
    require(status["state"] == "complete" and status["completed"] == status["planned"] == 64,
            f"Incomplete run for {stage}")
    hashes = {p.name: digest(p.read_bytes()) for p in (folder / "records").glob("*.json")}
    require(len(hashes) == 64 and hashes == status["record_sha256"], f"Changed records for {stage}")
    source = base / "inputs" / ("json_" + channel) / "input.json"
    require(digest(source.read_bytes()) == lock["input"], f"Changed inputs for {stage}")
    inputs = indexed(read(source)["items"], "family_id", 64)
    rows = [read(folder / "records" / name) for name in sorted(hashes)]
    actual = indexed(rows, "family_id", 64)
    require(set(actual) == set(inputs), f"Wrong families for {stage}")
    for fid, row in actual.items():
        item = inputs[fid]
        result = row["result"]
        require(row["channel"] == channel and row["task"] == NAV_TASK and row["input"] == lock["input"]
                and row["id"] == item["id"], f"Wrong response identity for {fid}")
        packet = item["packet"]
        wire = (source.parent / packet["file"]).read_bytes()
        require(result["status"] == "completed" and result["output_ids"]
                and result["packet_sha256"] == packet["sha256"] == digest(wire)
                and result["wire_bits"] == packet["wire_bits"] == len(wire) * 8,
                f"Invalid or missing response for {fid}")
    return actual


def score(run):
    from analyze_study import task_response, task_scores
    from navigation_agent import attach_task_response

    base = run / "experiments/calibration_json"
    families = read(STATE / "frozen/heldout/private_families.json")["families"]
    worlds = indexed([r for r in families if r["task"] == NAV_TASK], "family_id", 64)
    with ZipFile(ROOT / "state_replay/observations.zip") as z:
        baseline = indexed([json.loads(line) for line in z.open("graded_actual.jsonl")],
                           "receiver_record_id", 3072)
    observations = []
    for channel in PARENT_MANIFESTS:
        actual = load_outputs(base, channel)
        anchors = {fid for fid, row in actual.items() if "free_anchor_output_ids" in row}
        require(anchors == set(sorted(worlds)[::16]), f"Wrong anchor families in {channel}")
        for fid, family in sorted(worlds.items()):
            new = actual[fid]
            old = baseline[new["id"]]
            require(old["execution_status"] == "completed" and old["source_status"] == "valid"
                    and old["output_ids"] and old["wire_bits"] == new["result"]["wire_bits"],
                    f"Invalid original response for {fid}")
            if fid in anchors:
                require(new["free_anchor_output_ids"] == old["output_ids"], f"Anchor changed for {fid}")
            for mode, response in (("free", old), ("constrained", new["result"])):
                view = agent_view(family["episodes"]["original"], "B")
                adapted = task_response(family, attach_task_response(view, {"answer": response["answer"]}))
                outcome = task_scores(family, adapted)["original"]
                observations.append({"family": fid, "mode": mode, "channel": channel,
                                     "packet_bits": old["wire_bits"], "format": int(adapted["model_map_strict_format"]),
                                     "route": int(outcome["success"]), "strict": int(outcome["strict_success"]),
                                     "exact_map": int(adapted["map_exact_original"]),
                                     "abstains": int(response["answer"].strip().upper() == "UNKNOWN")})
    out = run / "navigation_comparison.csv"
    with out.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(observations[0]))
        writer.writeheader()
        writer.writerows(observations)
    reference = MEASURED / "tables/json/observations.csv"
    with reference.open(encoding="utf8", newline="") as f:
        expected = list(csv.DictReader(f))
    require(len(expected) == len(observations) == 384, "Incomplete observation table")
    mismatches = sum({k: str(v) for k, v in a.items()} != b for a, b in zip(observations, expected))
    require(not mismatches, f"{mismatches} rows differ from S4. See {out}")
    print("All 12 free-decoding anchors and 384 scored navigation observations match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "score"])
    parser.add_argument("run", type=Path, help="Output directory of prepare_run.py calibration")
    parser.add_argument("--records", type=Path, help="Published experiment-records.zip from v1")
    args = parser.parse_args()
    if args.action == "prepare":
        if args.records is None:
            parser.error("prepare requires --records")
        prepare(args.run.resolve(), args.records)
    else:
        score(args.run.resolve())
