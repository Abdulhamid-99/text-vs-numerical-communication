"""Prepare A-only calibration and B-only Qwen navigation inputs from sealed files."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != encoded:
        raise ValueError(f"Existing inputs differ: {path}")
    path.write_bytes(encoded)


def main(args):
    sys.path.insert(0, str(args.state / "runtime" / "thesis_study"))
    from private_tasks import NAV_TASK, QA_TASK, agent_view
    frozen = args.state / "frozen"
    calibration_file = frozen / "development" / "calibration.json"
    cal_manifest = read(frozen / "development" / "artifact_manifest.json")["files"]
    assert cal_manifest["calibration.json"]["sha256"] == sha(calibration_file)
    heldout = read(frozen / "heldout" / "private_families.json")["families"]
    calibration = read(calibration_file)["families"]
    assert not {f["family_id"] for f in heldout} & {f["family_id"] for f in calibration}
    out = args.output
    for task, tag in [(QA_TASK, "qa"), (NAV_TASK, "nav")]:
        subset = [f for f in calibration if f["task"] == task]
        assert len(subset) == len({f["family_id"] for f in subset}) == 32
        items = []
        for f in subset:
            assert f["split"] == "calibration" and set(f["episodes"]) == {"original", "alternate"}
            for variant in ["original", "alternate"]:
                items.append({"id": f["family_id"] + "_" + variant, "task": task,
                              "family_id": f["family_id"], "variant": variant,
                              "view": agent_view(f["episodes"][variant], "A")})
        write(out / ("calibration_" + tag) / "input.json", {"items": items, "source_sha256": sha(calibration_file)})
    source_manifest = read(args.archive / "artifact_manifest.json")["files"]
    for channel in ("text", "raw", "pca"):
        base = args.archive / ("qwen_" + channel + "_input")
        inp = base / "input.json"
        assert sha(inp) == source_manifest[inp.relative_to(args.archive).as_posix()]["sha256"]
        items = [i for i in read(inp)["items"] if i["task"] == NAV_TASK and i["condition"] == channel + "_generated"]
        assert len(items) == len({i["family_id"] for i in items}) == 64
        target = out / ("json_" + channel)
        for item in items:
            packet = item["packet"]
            src, dest = base / packet["file"], target / packet["file"]
            assert sha(src) == packet["sha256"] == source_manifest[src.relative_to(args.archive).as_posix()]["sha256"]
            assert src.stat().st_size * 8 == packet["wire_bits"] and item["source_status"] == "valid"
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and sha(dest) != packet["sha256"]:
                raise ValueError("Existing packet differs")
            shutil.copyfile(src, dest)
        write(target / "input.json", {"items": items, "model": "qwen", "source_sha256": sha(inp), "channel": channel})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("state", "archive", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    main(p.parse_args())
