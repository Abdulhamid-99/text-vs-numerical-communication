"""Create receiver-only files for post-review matched precision and adaptive ranks."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parents[1] / "code" / "state_transfer"
sys.path.insert(0, str(RELEASE / "runtime/src"))
from budgetfair.comm.pca_packet import encode_coefficients, load_asset, project


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def rank_under_cap(rows, codec, cap):
    # 64 header bytes plus a 4-byte scale per message position.
    code_bytes_per_row = (cap // 8 - 64) // rows - 4
    return max(0, min(512, code_bytes_per_row * (2 if codec == "int4" else 1)))


def main(run, output):
    files = json.loads((run / "artifact_manifest.json").read_bytes())["files"]
    status = json.loads((run / "run_status.json").read_bytes())
    assert status["status"] == "completed" and status["error"] is None
    def sealed(path):
        raw = path.read_bytes()
        ident = files[path.relative_to(run).as_posix()]
        assert len(raw) == ident["bytes"] and sha(raw) == ident["sha256"], path
        return raw
    plan_data = (RELEASE / "frozen/plan/protocol.json").read_bytes()
    plan = json.loads(plan_data)
    assert json.loads(sealed(run / "input_receipt.json"))["plan_sha256"] == sha(plan_data)
    output.mkdir(parents=True, exist_ok=False)
    for model, settings in plan["models"].items():
        incoming = output / model
        packets = incoming / "packets"
        packets.mkdir(parents=True)
        sender = run / (model + "_sender/runtime/stage")
        receiver = run / (model + "_pca_input")
        doc = json.loads(sealed(receiver / "input.json"))
        assert doc["plan_sha256"] == sha(plan_data) and doc["role"] == "B"
        items = {x["family_id"]: x for x in doc["items"] if x["condition"] == "pca_generated"}
        source_rows = [json.loads(line) for line in sealed(sender / "encodings.jsonl").splitlines()]
        captures = [x for x in source_rows if x["kind"] == "generated" and x["variant"] == "original"]
        assert len(items) == len(captures) == len({x["family_id"] for x in captures}) == 128
        records, counts = [], Counter()
        for task, binding in settings["tasks"].items():
            asset = load_asset(RELEASE / "frozen/plan/assets" / binding["basis_file"], expected_sha256=binding["basis_sha256"])
            selected = sorted([x for x in captures if x["task"] == task], key=lambda x: x["family_id"])
            assert len(selected) == 64
            for i, row in enumerate(selected):
                fid = row["family_id"]
                original = items[fid]
                assert row["source_status"] == original["source_status"] == "valid"
                src = sender / row["array_file"]
                assert sha(sealed(src)) == row["array_file_sha256"]
                x = np.load(src, allow_pickle=False)
                assert sha(x.astype("<f4", copy=False).tobytes()) == row["encoding"]["source_array_sha256"]
                coeff = project(x, asset, 512)
                codec = settings["pca_codec"]
                baseline_path = receiver / original["packet"]["file"]
                baseline_packet = sealed(baseline_path)
                baseline_sha = original["packet"]["sha256"]
                assert sha(baseline_packet) == baseline_sha == row["packets"]["pca"]["sha256"]
                assert encode_coefficients(coeff, asset, codec=codec) == baseline_packet, fid
                cap = binding["low_budget_bits"]
                rank = rank_under_cap(len(x), codec, cap)
                arms = [("matched", "int4" if codec == "int8" else "int8", 512),
                        ("adaptive", codec, rank)]
                if i == 0:
                    arms.insert(0, ("canary", codec, 512))
                for arm, precision, k in arms:
                    # Every rank is chosen by public packet geometry, never by outcomes.
                    data = encode_coefficients(coeff[:, :k], asset, codec=precision) if k else b""
                    bits = len(data) * 8
                    identical = data == baseline_packet
                    if arm == "adaptive":
                        assert bits <= cap
                        if k < 512:
                            assert len(encode_coefficients(coeff[:, :k+1], asset, codec=precision)) * 8 > cap
                    if arm == "canary":
                        assert identical
                    source = "new" if arm == "canary" or (k and not identical) else ("recorded_pca" if k else "recorded_no_message")
                    name = f"{arm}_{fid}.bin"
                    if k:
                        (packets / name).write_bytes(data)
                    records.append(dict(family_id=fid, task=task, arm=arm,
                        view=original["view"], model=model, rows=len(x), precision=precision, rank=k,
                        file="packets/"+name if k else None, packet_sha256=sha(data) if k else None,
                        wire_bits=bits, original_packet_sha256=baseline_sha, original_bits=len(baseline_packet)*8,
                        source=source, cap=cap))
                    counts[arm+"_"+source] += 1
        # Test unchanged end-to-end first, then the requested precision, then adaptive ranks.
        records.sort(key=lambda row: (["canary", "matched", "adaptive"].index(row["arm"]), row["family_id"]))
        save(incoming/"input.json", {"settings":settings, "model":model, "plan_sha256":sha(plan_data), "items":records})
        print(model, dict(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.run, args.output)
