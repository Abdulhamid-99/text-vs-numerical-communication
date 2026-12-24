"""CPU transfer of the released third-party XKV translator to paired private QA."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import statistics
import struct
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

BASE = Path(__file__).resolve().parent
RUNTIME = BASE.parents[1] / "code/state_transfer/runtime/thesis_study"
sys.path.insert(0, str(BASE / "kvloom/src"))
sys.path.insert(0, str(RUNTIME))
from private_tasks import agent_view, QA_TASK, score_answer


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def dump(path, data):
    write(path, json.dumps(data, indent=2, allow_nan=False).encode())


def load(path):
    return json.loads(path.read_bytes())


def episodes():
    path = BASE.parents[1] / "code/state_transfer/frozen/heldout/private_families.json"
    items = sorted([f for f in load(path)["families"] if f["task"] == QA_TASK],
                   key=lambda row: row["family_id"])
    assert len(items) == len({f["family_id"] for f in items}) == 64
    return items


def prepare():
    items = []
    for family in episodes():
        original, alternate = (family["episodes"][v] for v in ["original", "alternate"])
        assert agent_view(original, "B") == agent_view(alternate, "B")
        items.append({"id": family["family_id"], "a_original": agent_view(original, "A"),
                      "a_alternate": agent_view(alternate, "A"), "b": agent_view(original, "B")})
    dump(BASE / "role_views.json", items)


def frame(kind, body):
    return struct.pack("<4sI", kind, len(body)) + body


def unframe(kind, packet):
    tag, count = struct.unpack("<4sI", packet[:8])
    assert tag == kind and count == len(packet) - 8
    return packet[8:]


def main(limit=64):
    import torch
    import transformers
    from safetensors.torch import load as unpack, save as pack
    from kvloom.adapters.qwen3 import Qwen3Adapter
    from kvloom.cache.ops import add_residual, stack_layers, take_common_suffix
    from kvloom.session.channel import LatentChannel
    from kvloom.training.checkpoint import CheckpointMetadata, load_translator
    from kvloom.translator.protocol import Residual

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    plan = load(BASE / "protocol.json")
    weights = BASE / "weights/qwen3_0_6b"
    with (weights / "model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == plan["model_weights_sha256"]
    translator_file = BASE / "weights/translator" / plan["translator"]
    metadata = CheckpointMetadata.read(translator_file)
    assert metadata.sharer_model == metadata.receiver_model == plan["model"]
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(weights), local_files_only=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        str(weights), dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
    ).eval()
    geometry = Qwen3Adapter().geometry(model.config)
    # The release tags its serialized tensors with their CUDA device. Remap only the
    # device, then let the release loader check every tensor hash against its sidecar.
    cpu_file = translator_file.with_suffix(".cpu.pt")
    if not cpu_file.exists():
        torch.save(torch.load(translator_file, weights_only=True, map_location="cpu"), cpu_file)
    write(CheckpointMetadata.sidecar_path(cpu_file), CheckpointMetadata.sidecar_path(translator_file).read_bytes())
    tr = load_translator(cpu_file, sharer_geometry=geometry, receiver_geometry=geometry).eval()
    channel = LatentChannel(sharer=model, receiver=model, translator=tr)
    output = BASE / "results"
    (output / "packets").mkdir(exist_ok=True, parents=True)
    (output / "families").mkdir(exist_ok=True)
    binding = sha((BASE / "protocol.json").read_bytes() + Path(__file__).read_bytes()
                  + (BASE / "role_views.json").read_bytes() + translator_file.read_bytes())
    dump(output / "identity.json", {"binding": binding, "torch": torch.__version__,
         "transformers": transformers.__version__, "device": str(next(model.parameters()).device),
         "base_dtype": str(next(model.parameters()).dtype), "translator_dtype": str(next(tr.parameters()).dtype),
         "translator_parameters": tr.trainable_parameters(), "translator_file_sha256": sha(translator_file.read_bytes()),
         "translator_weights_hash": metadata.weights_hash, "geometry": geometry.__dict__})
    def tokens(system, user):
        rendered = tokenizer.apply_chat_template([{"role":"system","content":system},
            {"role":"user","content":user}], tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        return tokenizer(rendered, return_tensors="pt", add_special_tokens=False).input_ids

    def receiver_ids(b, message):
        lines = (["Incoming directory:\n" + message] if message is not None else [])
        lines.extend(["Registry:\n" + b["private_context"], b["query"], "Reply with only the 16-letter code."])
        return tokens(b["public_instruction"], "\n\n".join(lines))

    def decode(prefix, count, injected=None):
        if injected is None:
            ids = channel.generate_receiver_only(receiver_ids=prefix, max_new_tokens=count,
                                                 eos_token_id=tokenizer.eos_token_id)
        else:
            ids = channel.greedy_from_cache(injected, prefix[:, -1:], count, tokenizer.eos_token_id)
        return {"text": tokenizer.decode(ids[0], skip_special_tokens=True),
                "output_ids": ids[0].tolist(), "limit_reached": ids.shape[1] == count}

    def wire_packet(fid, variant, kind, payload):
        path = output / "packets" / f"{fid}_{variant}_{kind.decode()}.bin"
        data = frame(kind, payload)
        write(path, data)
        stored = path.read_bytes()
        assert stored == data
        return unframe(kind, stored), {"bytes":len(stored),"sha256":sha(stored),"name":path.name}

    def sender(fid, variant, a):
        ids = tokens(a["public_instruction"], a["private_context"])
        generated = decode(ids, 96)
        body, text_record = wire_packet(fid, variant, b"TXT1", generated["text"].encode("utf-8"))
        src = channel.prefill_sharer(ids)
        k, v = stack_layers(take_common_suffix(src))
        k, v = tr.sharer_pooler(k.float(), v.float(), None)
        original = {"k": k.contiguous(), "v": v.contiguous()}
        wire, num_record = wire_packet(fid, variant, b"XKV1", pack(original))
        decoded = unpack(wire)
        assert all(torch.equal(original[name], decoded[name]) for name in original)
        return body.decode("utf-8"), generated, text_record, decoded, num_record, src

    def receive_numerical(pooled, b, src):
        ids = receiver_ids(b, None)
        rcache = channel.prefill_receiver(ids[:, :-1])
        rkey, rval = stack_layers(take_common_suffix(rcache))
        dtype = rkey.dtype
        rkey, rval = rkey.float(), rval.float()
        local = tr.receiver_pooler(rkey, rval, None)
        aligned = [tr.layer_map(pooled[key]) for key in ("k", "v")]
        memory = tr.memory(*aligned, *local)
        dk, dv = tr.retrieval(rkey, rval, memory, padding_mask=None)
        delta = Residual.from_stacked(delta_keys=dk.to(dtype), delta_values=dv.to(dtype))
        delivered = add_residual(rcache, delta_keys=delta.delta_keys, delta_values=delta.delta_values)
        # The controls and recorded inference consume the packet-split cache. The intact
        # library runs here only to verify identity, including every layer of that cache.
        reference = channel.translate(src, rcache).cache
        assert all(torch.equal(i, j) for left, right in [(delivered.keys, reference.keys),
                   (delivered.values, reference.values)] for i, j in zip(left, right, strict=True))
        return decode(ids, 32, delivered)

    items = load(BASE / "role_views.json")
    started = time.time()
    with torch.inference_mode():
        for i, item in enumerate(items[:limit], start=1):
            fid, bv = item["id"], item["b"]
            path = output / "families" / (fid + ".json")
            if path.exists():
                assert load(path)["binding"] == binding
                continue
            row = {"id":fid, "binding":binding, "conditions":{}}
            row["conditions"]["no_message"] = decode(receiver_ids(bv,None), 32)
            for variant in ("original","alternate"):
                av = item["a_"+variant]
                msg, generation, wire_t, pooled, wire_x, src = sender(fid,variant,av)
                text_ans = decode(receiver_ids(bv,msg),32)
                numerical_ans = receive_numerical(pooled, bv, src)
                row["conditions"][variant] = {"text":text_ans,"text_wire":wire_t,"sender":generation,
                    "numerical":numerical_ans, "numerical_wire":wire_x, "matches_intact_cache":True}
                if variant == "original":
                    canonical, canonical_wire = wire_packet(fid, "oracle", b"TXT1", av["private_context"].encode())
                    oracle_ans = text_ans if canonical.decode() == msg else decode(receiver_ids(bv,canonical.decode()),32)
                    row["conditions"]["canonical_text"] = {**oracle_ans,"wire":canonical_wire,
                        "reused_identical":canonical.decode() == msg}
            dump(path, row)
            dump(output / "status.json", {"status":"running","complete":i,"expected":64,
                "binding":binding,"seconds_this_invocation":time.time()-started})
            print(i, fid, round(time.time()-started,1), flush=True)
    dump(output / "status.json", {"status":"completed" if limit==64 else "partial",
        "complete":limit,"expected":64,"binding":binding})


def score():
    results = BASE / "results"
    status = load(results / "status.json")
    assert status["status"] == "completed" and status["complete"] == 64
    records = []
    for fam in episodes():
        row = load(results / "families" / (fam["family_id"] + ".json"))
        assert row["binding"] == status["binding"]
        c = row["conditions"]
        rec = {"id":fam["family_id"]}
        for variant in ("original","alternate"):
            world = fam["episodes"][variant]
            for condition in ["numerical","text","no_message"]:
                case = c[variant][condition] if condition != "no_message" else c["no_message"]
                if condition != "no_message":
                    wire = c[variant][condition+"_wire"]
                    raw = (results/"packets"/wire["name"]).read_bytes()
                    assert len(raw)==wire["bytes"] and sha(raw)==wire["sha256"]
                    rec[condition+"_bytes_"+variant] = len(raw)
                    if condition=="text":
                        assert unframe(b"TXT1",raw).decode() == c[variant]["sender"]["text"]
                rec[condition+"_"+variant] = score_answer(world, case["text"])
        rec["canonical_text"] = score_answer(fam["episodes"]["original"], c["canonical_text"]["text"])
        records.append(rec)
    def counts(c):
        return {v:sum(r[c+"_"+v]["success"] for r in records) for v in ["original","alternate"]} | {
            "joint":sum(r[c+"_original"]["success"] and r[c+"_alternate"]["success"] for r in records)}
    summary = {c:counts(c) for c in ["numerical","text","no_message"]}
    summary["original_discordant"] = dict(collections.Counter(
        f"text_{int(r['text_original']['success'])}_xkv_{int(r['numerical_original']['success'])}" for r in records))
    summary["oracle_original"] = sum(r["canonical_text"]["success"] for r in records)
    for c in ["numerical","text"]:
        summary[c+"_mean_original_bytes"]=statistics.mean(r[c+"_bytes_original"] for r in records)
        summary[c+"_max_original_bytes"]=max(r[c+"_bytes_original"] for r in records)
        summary[c+"_admitted_in_reference_low"]=sum(8*r[c+"_bytes_original"]<=108714 for r in records)
    summary.update(n=64,binding=status["binding"],intact_cache_identities=128)
    dump(results/"scored_families.json", records)
    dump(results/"summary.json", summary)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare","run","score"])
    parser.add_argument("--limit",type=int,default=64, choices=range(1,65))
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "run":
        main(args.limit)
    else:
        score()
