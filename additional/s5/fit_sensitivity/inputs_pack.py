"""Losslessly pack or verify the original Llama QA arrays for the fit sensitivity replay.

Requirements: Python 3 and NumPy. All external file digests are SHA-256.
The .xz file contains the original float32 frozen mean, row references and the
reversible, shuffled upper 16 bits of the float32 activation words. Each input
matrix is verified to have zero lower 16 bits. Blocks reset at the boundary
between calibration and held-out data. The optional storage predictor compares
earlier occurrences of the same token solely to encode bytes.
"""
import argparse
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np

TASK = "private_multidocument_qa_v1"
WIDTH = 4096
CAN_MANIFEST = "7a72181584a49ce9978548440873dd30c8710aaa55675177a315fae1643d6bf2"
HOLD_MANIFEST = "0c78f430fc002805ae52f7091427247d1d77bdab04e89a2b9e044597244bb676"
TRACE = "9fdb5028601dac9b5d2fd3f64669b36e16480d02e009dbb252cc889549c3e21c"
ENCODINGS = "56f9362e39403387f3007ae2fb28c5e23398e2be0b801ceaa6060685e91f635e"
BASIS = "5661463793fcae9ef14104c5a2848fbad6833b66a2bebdd2a78c157fc038a54d"
MAGIC = b"PCAQA01\0"


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verified(path, expected):
    data = path.read_bytes()
    check(digest(data) == expected, "File checksum mismatch: " + str(path))
    return data


def matrix_digest(x):
    return digest(x.astype("<f4", copy=False).tobytes(order="C"))


def original_inputs(cal, hold, basis):
    state = "llama_sender/runtime/stage/"
    records, arrays, tokens = [[], []], [[], []], [[], []]
    cm = json.loads(verified(cal/"artifact_manifest.json", CAN_MANIFEST))["files"]
    hm = json.loads(verified(hold/"artifact_manifest.json", HOLD_MANIFEST))["files"]
    check(cm["calibration_trace.jsonl"]["sha256"] == TRACE and
          hm[state+"encodings.jsonl"]["sha256"] == ENCODINGS, "Source index identity")
    clines = [json.loads(l) for l in verified(cal/"calibration_trace.jsonl", TRACE).splitlines()]
    hlines = [json.loads(l) for l in verified(hold/(state+"encodings.jsonl"), ENCODINGS).splitlines()]
    cselected = [r for r in clines if r["task"] == TASK]
    hselected = sorted((r for r in hlines if (r["task"], r["kind"], r["variant"]) ==
                        (TASK, "generated", "original")), key=lambda r:r["family_id"])
    for group, selected in enumerate((cselected, hselected)):
        for r in selected:
            if group == 0:
                check(r["generation_performed"] is False, "Unexpected generated calibration input")
                relative = "calibration_states/" + r["file"]
                root, manifest, sha = cal, cm, r["sha256"]
            else:
                check(r["source_status"] == "valid", "Unusable held-out record")
                relative = state + r["array_file"]
                root, manifest, sha = hold, hm, r["array_file_sha256"]
            path = root/relative
            check(manifest[relative]["sha256"] == sha, "Mismatch between trace and archive")
            verified(path, sha)
            x = np.load(path, allow_pickle=False)
            enc = r["encoding"]
            check(x.dtype == np.float32 and np.isfinite(x).all() and x.shape ==
                  (len(enc["message_token_ids"]), WIDTH) and list(x.shape) == enc["shape"],
                  "Unexpected source matrix")
            check((x.view(np.uint32) & 0xffff == 0).all(), "Lower word contains nonzero bits")
            arr_sha = matrix_digest(x)
            check(enc["source_array_sha256"] == arr_sha, "Source matrix identity mismatch")
            rec = {"family": r["family_id"], "variant": r["variant"], "shape": list(x.shape),
                   "file": relative, "file_sha256": sha, "digest": arr_sha}
            if group == 1:
                pr = r["packets"]["pca"]
                pb = verified(root/(state+pr["file"]), pr["sha256"])
                check(manifest[state+pr["file"]]["sha256"] == pr["sha256"] and
                      len(pb)*8 == pr["wire_bits"], "Archived byte count mismatch")
                rec["wire_bits"] = pr["wire_bits"]
            records[group].append(rec)
            arrays[group].append(x)
            tokens[group].append(enc["message_token_ids"])
    verified(basis, BASIS)
    with np.load(basis, allow_pickle=False) as asset:
        mean = asset["mean"].copy()
    check(mean.dtype == np.float32 and mean.shape == (WIDTH,), "Unexpected mean")
    return records, arrays, tokens, mean


def validate_design(groups):
    check(len(groups[0]) == len(groups[1]) == 64, "Unexpected record counts")
    cs = {(r["family"], r["variant"]) for r in groups[0]}
    hs = [(r["family"], r["variant"]) for r in groups[1]]
    check(cs == {(f"calibration_qa_{i:05}",v) for i in range(32) for v in ("original","alternate")},
          "Incomplete canonical calibration families")
    check(hs == [(f"heldout_qa_{i:05}", "original") for i in range(64)],
          "Incomplete generated-original held-out families")


def pack_group(arrays, tokens):
    # Numeric ordering of finite bfloat16 bit strings makes nearby floats have
    # nearby integers across exponent boundaries. Retain signed zero exactly.
    u = ((np.concatenate(arrays).view(np.uint32) >> 16).astype(np.uint16))
    o = np.where(u & 0x8000, ~u, u ^ 0x8000).astype(np.uint16)
    encoded = u.copy()
    refs = []
    earlier = {}
    for sequence in tokens:
        for j, token in enumerate(sequence):
            keys = [tuple(sequence[max(0,j+1-n):j+1]) for n in (1,2,3,4)]
            ref = next((earlier[k] for k in reversed(keys) if k in earlier), -1)
            i = len(refs)
            refs.append(ref)
            if ref >= 0:
                d = (o[i] - o[ref]).view(np.int16)
                encoded[i] = (d << 1).view(np.uint16) ^ (d >> 15).view(np.uint16)
            for key in keys:
                earlier[key] = i
    check(len(refs) < 32768, "Row reference overflow")
    return np.asarray(refs, dtype="<i2").tobytes() + (
        encoded.astype("<u2").view(np.uint8).reshape(-1,2).T.copy().tobytes()
    )


def decode_group(blob, records):
    n = sum(r["shape"][0] for r in records)
    check(len(blob)==n*2*(1+WIDTH), "Unexpected group length")
    refs = np.frombuffer(blob, "<i2", count=n)
    b = np.frombuffer(blob[n*2:], np.uint8).reshape(2,-1).T.copy()
    encoded = b.view("<u2").reshape(n, WIDTH).astype(np.uint16, copy=False)
    ordered = np.empty_like(encoded)
    u = np.empty_like(encoded)
    for i, ref in enumerate(refs):
        check(-1 <= ref < i, "Invalid backward row reference")
        q = encoded[i]
        if ref < 0:
            u[i] = q
            ordered[i] = np.where(q & 0x8000, ~q, q ^ 0x8000)
        else:
            delta = (q >> 1) ^ (np.uint16(0) - (q & 1))
            ordered[i] = ordered[ref] + delta
            u[i] = np.where(ordered[i] & 0x8000, ordered[i] ^ 0x8000, ~ordered[i])
    x = (u.astype(np.uint32) << 16).view(np.float32)
    out, start = [], 0
    for rec in records:
        end = start + rec["shape"][0]
        y = x[start:end].copy()
        check(y.shape == tuple(rec["shape"]) and matrix_digest(y) == rec["digest"],
              "Restored matrix checksum differs for " + rec["family"])
        out.append((rec, y))
        start = end
    return out


def load_inputs(index_path, pack_path):
    """Return (calibration [(metadata,matrix)], held_out [(metadata,matrix)], mean)."""
    idx = json.loads(Path(index_path).read_text(encoding="utf-8"))
    check(idx["schema"] == "LlamaQA-fit-inputs-1", "Unsupported input pack")
    g = (idx["calibration"], idx["heldout"])
    validate_design(g)
    n = WIDTH*4 + len(MAGIC) + sum(r["shape"][0]*2*(WIDTH+1) for group in g for r in group)
    block = lzma.LZMADecompressor().decompress(verified(Path(pack_path), idx["pack_sha256"]), max_length=n+1)
    check(len(block)==n and block.startswith(MAGIC), "Unexpected payload")
    pos = len(MAGIC)
    mean = np.frombuffer(block[pos:pos+WIDTH*4], "<f4").astype(np.float32, copy=True)
    check(matrix_digest(mean)==idx["sources"]["mean_sha256"], "Incorrect common mean")
    pos += WIDTH*4
    split = pos + sum(r["shape"][0]*2*(WIDTH+1) for r in g[0])
    return decode_group(block[pos:split], g[0]), decode_group(block[split:],g[1]), mean


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--canonical", type=Path, required=True, help="Original probes/llama_pca_dev4 directory")
    p.add_argument("--heldout", type=Path, required=True, help="Original results/heldout_v3 directory")
    p.add_argument("--basis", type=Path, required=True, help="Frozen plan Llama QA basis NPZ")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--verify", action="store_true", help="Check existing package against all original arrays")
    args = p.parse_args()
    records, arrays, tokens, mean = original_inputs(args.canonical,args.heldout,args.basis)
    validate_design(records)
    idx = args.out/"source-index.json"
    pack = args.out/"inputs.xz"
    if not args.verify:
        args.out.mkdir(exist_ok=True, parents=True)
        data = MAGIC + mean.astype("<f4").tobytes() + b"".join(
            pack_group(a, t) for a,t in zip(arrays,tokens))
        compressed = lzma.compress(data, format=lzma.FORMAT_XZ, preset=6)
        pack.write_bytes(compressed)
        meta = {"schema": "LlamaQA-fit-inputs-1", "task": TASK, "width": WIDTH,
                "pack_sha256": digest(compressed), "pack_bytes": len(compressed),
                "sources": {"canonical_manifest_sha256": CAN_MANIFEST, "heldout_manifest_sha256": HOLD_MANIFEST,
                            "canonical_trace_sha256": TRACE, "sender_encodings_sha256": ENCODINGS,
                            "frozen_basis_sha256": BASIS, "mean_sha256": matrix_digest(mean)},
                "calibration": records[0],"heldout": records[1]}
        idx.write_bytes((json.dumps(meta, indent=2)+"\n").encode("utf-8"))
    cal, held, restored = load_inputs(idx, pack)
    check(np.array_equal(mean.view(np.uint32),restored.view(np.uint32)), "Frozen mean differs")
    for a, rows, raw in zip((cal,held),records,arrays):
        check(len(a)==len(rows), "Record count mismatch")
        for (m,x),r,y in zip(a,rows,raw):
            check(m==r and np.array_equal(x.view(np.uint32), y.view(np.uint32)), "Original bits differ")
    print(f"Verified 64 canonical calibration matrices, 64 generated-original held-out matrices, frozen mean; {pack.stat().st_size:,} bytes.")


if __name__ == "__main__":
    main()
