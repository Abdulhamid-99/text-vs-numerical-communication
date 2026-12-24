"""Independent revision runs. Mount only the named A or B input at /input."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from budgetfair.model.pca_transport import receive_projected_packet
from budgetfair.model.span_transport import receive_packet, receive_text
from common import encode_with_states, generate, read_json, write_json
from grid_grammar import TokenGrammar
from navigation_agent import private_goal_context
from study_worker import load_client, runtime_identity
from task_prompts import receiver_parts, sender_encoding_prompt, sender_messages
from budgetfair.comm.pca_packet import load_asset


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, value):
    write_json(path, value)


@contextmanager
def constrained(model, grammar):
    original = model.generate
    def wrapped(**kwargs):
        if "prefix_allowed_tokens_fn" in kwargs:
            raise ValueError("An existing decoding constraint would confound the comparison")
        return original(prefix_allowed_tokens_fn=grammar.callback(kwargs["input_ids"].shape[1]), **kwargs)
    model.generate = wrapped
    try:
        yield
    finally:
        model.generate = original


def run(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    (root / "records").mkdir(exist_ok=True)
    input_file = args.input / "input.json"
    data = read_json(input_file)
    settings = read_json(args.plan)["models"][args.model]
    items = data["items"]
    if len(items) != 64 or len({i["id"] for i in items}) != 64:
        raise ValueError("Expected exactly 64 predeclared inputs")
    is_json = args.mode == "json"
    if is_json and (args.model != "qwen" or data["channel"] not in {"text", "raw", "pca"}):
        raise ValueError("Invalid constrained decoding arm")
    if {i["task"] for i in items} != {items[0]["task"]}:
        raise ValueError("Use one task per run")
    task = items[0]["task"]
    if any(set(i["view"]) != ({"task","private_context","public_instruction","query"} if is_json else
                              {"task","private_context","public_instruction"}) for i in items):
        raise ValueError("Unexpected field in agent view")
    lock = {"mode": args.mode, "model": args.model, "input": digest(input_file),
            "plan": digest(args.plan), "implementation": digest(Path(__file__)),
            "grammar": digest(Path(__file__).with_name("grid_grammar.py")), "task": task}
    if (root / "lock.json").exists() and read_json(root / "lock.json") != lock:
        raise ValueError("Cannot resume a different experiment")
    atomic(root / "lock.json", lock)
    client, seconds = load_client(settings)
    atomic(root / "identity.json", {"seconds": seconds, "runtime": runtime_identity(client, settings)})
    if is_json:
        pieces = TokenGrammar.token_pieces(client.tokenizer)
        eos = client.model.generation_config.eos_token_id
        grammars = {}
        anchor_ids = {i["id"] for i in sorted(items,key=lambda x:x["family_id"])[::16]}
        if data["channel"] == "pca":
            info = settings["tasks"][task]
            asset = load_asset(args.assets / info["basis_file"], expected_sha256=info["basis_sha256"])
    else:
        (root / "arrays").mkdir(exist_ok=True)
        encoding_prompt = sender_encoding_prompt(client, task)
    done = 0
    for item in items:
        identity = item["id"]
        if Path(identity).name != identity:
            raise ValueError("Invalid input ID")
        record = root / "records" / (identity + ".json")
        if record.exists():
            row = read_json(record)
            if row["id"] != identity or row["input"] != lock["input"]:
                raise ValueError("Wrong resumed record")
            if not is_json and row["usable"] and digest(root / row["array"]) != row["array_sha256"]:
                raise ValueError("Resumed capture differs")
        else:
            started = time.perf_counter()
            row = {"id": identity, "family_id": item["family_id"], "input": lock["input"], "task": task}
            if is_json:
                channel = data["channel"]
                info = item["packet"]
                src = args.input / info["file"]
                if digest(src) != info["sha256"] or src.stat().st_size*8 != info["wire_bits"]:
                    raise ValueError("Packet verification failed")
                packet = src.read_bytes()
                prompt, _ = receiver_parts(client, item["view"])
                n, m, _, _ = private_goal_context(item["view"])
                if (n,m) not in grammars:
                    grammars[n,m] = TokenGrammar(client.tokenizer, n,m,eos,pieces)
                def receive():
                    if channel == "text":
                        return receive_text(client, prompt, packet)
                    elif channel == "raw":
                        return receive_packet(client, prompt, packet, expected_layer=settings["layer"])
                    return receive_projected_packet(client, prompt, packet, asset, expected_layer=settings["layer"],
                                                    expected_dimensions=settings["pca_rank"], expected_codec=settings["pca_codec"])
                if identity in anchor_ids:
                    anchor = receive()
                    if anchor["status"] != "completed" or not anchor["output_ids"]:
                        raise RuntimeError("Incomplete unconstrained anchor generation")
                    row["free_anchor_output_ids"] = anchor["output_ids"]
                with constrained(client.model, grammars[n,m]):
                    result = receive()
                if result["status"] != "completed" or not result["output_ids"] or result["packet_sha256"] != info["sha256"]:
                    raise ValueError("Incomplete / misbound receiver output")
                row.update(result=result, channel=channel)
            else:
                trace = generate(client, sender_messages(item["view"]))
                message = trace["text"]
                length = len(client.tokenizer.encode(message, add_special_tokens=False))
                row.update(trace=trace, variant=item["variant"], usable=1 <= length <= 128,
                           tokens=length, exact_canonical=message == item["view"]["private_context"])
                if row["usable"]:
                    _, encoding, array = encode_with_states(client, encoding_prompt, message, layer=settings["layer"], codec="int4")
                    relative = "arrays/" + identity + ".npy"
                    np.save(root / relative, array, allow_pickle=False)
                    row.update(encoding=encoding, array=relative, array_sha256=digest(root / relative))
            row["seconds"] = time.perf_counter() - started
            atomic(record, row)
        done += 1
        atomic(root / "status.json", {"state":"running", "completed":done, "planned":len(items)})
    atomic(root / "status.json", {"state":"complete", "completed":done, "planned":len(items),
                                  "record_sha256":{p.name:digest(p) for p in sorted((root/"records").glob("*.json"))}})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["json", "capture"])
    p.add_argument("--model", choices=["qwen","llama"], required=True)
    for name in ("input", "plan", "assets", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    try:
        run(args)
    except BaseException:
        if args.output.is_dir():
            atomic(args.output / "failure.json", {"traceback":traceback.format_exc()})
        raise
