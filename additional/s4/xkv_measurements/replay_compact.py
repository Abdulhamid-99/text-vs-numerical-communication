"""Recompute XKV comparison scores and transmitted sizes from compact S4 records."""
import hashlib
import json
from pathlib import Path
import re
import statistics
import struct


def score(raw, target):
    codes = set(re.findall(r"(?<!\w)[A-Z]{16}(?!\w)", raw))
    return codes == {target}


def run():
    base = Path(__file__).resolve().parent
    read = lambda name: json.loads((base/name).read_bytes())
    for name, digest in read("manifest_sha256.json").items():
        assert hashlib.sha256((base/name).read_bytes()).hexdigest() == digest, name
    rows = [json.loads(line) for line in (base/"family_records.jsonl").read_bytes().splitlines()]
    assert len(rows) == len({r["id"] for r in rows}) == 64
    expected = read("summary.json")
    counts = {arm: {key:0 for key in ("original","alternate","joint")}
              for arm in ("text","numerical","no_message")}
    sizes = {arm:[] for arm in ("text","numerical")}
    oracle_successes = 0
    for f in rows:
        query = re.fullmatch(r"What is the code for subject ([A-Z]+)\?",f["question"]).group(1)
        registry = dict(x.split("=") for x in f["registry"].splitlines())
        both = {arm: [] for arm in counts}
        targets = []
        for version in ("original","alternate"):
            v = f[version]
            directory = dict(x.split(">") for x in v["directory"].splitlines())
            gold = registry[directory[query]]
            targets.append(gold)
            generated = v["text_message"].encode("utf-8")
            frame = b"TXT1" + struct.pack("<I", len(generated)) + generated
            assert len(frame) == v["text_packet"]["bytes"]
            assert hashlib.sha256(frame).hexdigest() == v["text_packet"]["sha256"]
            # Header is retained. The compact record omits numerical float buffers.
            header = bytes.fromhex(v["numerical_wire_prefix_hex"])
            assert header[:4] == b"XKV1"
            size = int.from_bytes(header[4:8],"little")
            hlen = int.from_bytes(header[8:16],"little")
            assert len(header)==16+hlen
            metadata = json.loads(header[16:])
            offsets = []
            for tensor in metadata.values():
                assert tensor["dtype"]=="F32" and tensor["shape"]==[1,28,8,3,128]
                a,b = tensor["data_offsets"]
                assert b-a == 28*8*3*128*4
                offsets.append([a,b])
            offsets.sort()
            assert offsets == [[0,344064],[344064,688128]] and set(metadata)=={"k","v"}
            assert size == hlen+8+688128 and size+8 == v["numerical_packet"]["bytes"]
            for arm, response in [("text",v["text_answer"]),("numerical",v["numerical_answer"]),
                                  ("no_message",f["no_message_answer"])]:
                correct = score(response,gold)
                both[arm].append(correct)
                counts[arm][version] += correct
            if version == "original":
                sizes["text"].append(len(frame))
                sizes["numerical"].append(size+8)
                oracle_successes += score(f["canonical_text_answer"],gold)
        assert targets[0] != targets[1]
        for arm, matched in both.items():
            counts[arm]["joint"] += all(matched)
    for arm, result in counts.items():
        assert result==expected[arm], arm
    assert oracle_successes==expected["oracle_original"]
    for arm, lengths in sizes.items():
        assert statistics.mean(lengths)==expected[arm+"_mean_original_bytes"]
        assert max(lengths)==expected[arm+"_max_original_bytes"]
        assert sum(8*n<=108714 for n in lengths)==expected[arm+"_admitted_in_reference_low"]
    print(json.dumps({"status":"verified","families":64,"counts":counts,"oracle_original":oracle_successes,
          "original_mean_packet_bytes":{a:statistics.mean(v) for a,v in sizes.items()}},indent=2))


if __name__ == "__main__":
    run()
