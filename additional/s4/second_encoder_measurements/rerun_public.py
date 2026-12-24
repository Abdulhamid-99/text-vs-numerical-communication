"""Regenerate every packet and top ten from public benchmark inputs and model weights."""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import tempfile

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PIN = "67d48b831f5488c86ae36a8fc97a7939dbc5fe73"


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def frame(parts):
    """Length-frame each byte string so different item boundaries cannot collide."""
    h = hashlib.sha256()
    for b in parts:
        h.update(len(b).to_bytes(8, "big"))
        h.update(b)
    return h.hexdigest()


def ascii_json(x):
    return json.dumps(x, ensure_ascii=True, separators=(",", ":")).encode("ascii")


def prepare_weights(module, directory, repo, revision, expected):
    directory.mkdir(exist_ok=True, parents=True)
    for name, expected_hash in expected.items():
        out = directory / name
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(delete=False, dir=out.parent) as handle:
                temp = Path(handle.name)
            try:
                module.download_file(f"https://huggingface.co/{repo}/resolve/{revision}/{name}?download=true", temp)
                require(digest(temp) == expected_hash, f"Unexpected download: {name}")
                temp.replace(out)
            finally:
                temp.unlink(missing_ok=True)
        require(digest(out) == expected_hash, f"Unexpected model input: {name}")


def prepare_arguana(ctx, cache, scratch):
    # Reconstruct the supervised split and the eligible document-only IDF from scratch.
    beir = scratch / "arguana_inputs"
    beir.mkdir()
    archive = cache / "arguana.zip"
    ctx.arg.prepare_inputs(beir, archive if archive.is_file() else None)
    docs, qs, qrels = ctx.arg.load_records(beir)
    split = ctx.arg.build_split(docs, qs, qrels)
    require(ctx.model.canonical_hash(split) == ctx.model.PROTOCOL["split_sha256_canonical"], "ArguAna split")
    counts = Counter()
    for i in split["fit_corpus"]:
        counts.update(set(ctx.study.words(ctx.study.text(docs[i]))))
    idf = {"N": len(split["fit_corpus"]), "df": counts}
    ctx.model.verify_idf(idf)
    tids, cids = split["test"], split["receiver_corpus"]
    ids = [docs[i]["_id"] for i in cids]
    keys = [qs[i]["_id"] for i in tids]
    clusters = defaultdict(list)
    for i, key in zip(tids, keys, strict=True):
        clusters[split["query_component_ids"][str(i)]].append(key)
    require(not set(clusters).intersection(split["dev_components"]), "Split overlap")
    return ctx.bench.Dataset(keys, [qs[i]["text"] for i in tids], ids, [ctx.study.text(docs[i]) for i in cids], ids,
                             {k: set(qrels[k]) for k in keys}, [clusters[c] for c in sorted(split["test_components"])]), idf


def enc(model, texts):
    vectors = model.encode(texts, batch_size=128, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=False)
    require(vectors.shape == (len(texts), 1024) and vectors.dtype == np.float32 and np.isfinite(vectors).all(), "Incomplete encoding")
    return vectors[:, :384].copy()


def from_inputs(ctx, data, idf, prefix, encoder, tokenizer):
    prefix.mkdir()
    st = ctx.study
    qvec = enc(encoder, data.queries)
    n = len(qvec)
    for i, (s, v) in enumerate(zip(data.queries, qvec, strict=True)):
        text = st.make_text(s, "lead_keywords", "tokens", 64, tokenizer, idf)
        require(8 <= len(text) <= 64, "Text packet length")
        (prefix / f"{i:04d}.text").write_bytes(text)
        for dim in (256, 384):
            body = np.packbits(v[:dim] >= 0, bitorder="little").tobytes()
            (prefix / f"{i:04d}.sign{dim}").write_bytes(st.HEADER.pack(b"SR", 1, 11, dim, 0) + body)
    def delivered(key):
        return [(prefix / f"{i:04d}.{key}").read_bytes() for i in range(n)]
    texts = delivered("text")
    decoded = [st.receive_text(p, 64, tokenizer) for p in texts]
    text_embeddings = enc(encoder, decoded)
    docs = enc(encoder, data.corpus)
    vectorizer, bm25 = st.bm25_index(data.corpus)
    sparse = (vectorizer.transform(decoded).astype(bool).astype(float) @ bm25.T).toarray()
    actual = {"query_order": frame(ascii_json(q) for q in data.query_ids), "text": frame(texts)}
    computed = {}
    for dim in (256, 384):
        messages = delivered(f"sign{dim}")
        require(all(st.HEADER.unpack(p[:8]) == (b"SR", 1, 11, dim, 0) and len(p) == 8 + dim // 8 <= 64 for p in messages), "Sign wire")
        signs = np.stack([np.unpackbits(np.frombuffer(p[8:], np.uint8), bitorder="little") for p in messages]).astype(np.float32) * 2 - 1
        actual[f"sign{dim}"] = frame(messages)
        corpus = st.norm(docs[:, :dim])
        sign = ctx.metrics.rank_scores(st.norm(signs) @ corpus.T, data.aliases)
        text = ctx.metrics.rank_scores(st.rrf(st.norm(text_embeddings[:, :dim]) @ corpus.T, sparse, data.aliases), data.aliases)
        measured = {}
        for channel, top in (("sign", sign), ("text", text)):
            rankings = [[data.doc_ids[j] for j in row] for row in top]
            actual[f"top{dim}_{channel}"] = frame(ascii_json([q, r]) for q, r in zip(data.query_ids, rankings, strict=True))
            measured[channel] = ctx.metrics.evaluate(top, data.query_ids, data.aliases, data.qrels)[:, 2]
        computed[str(dim)] = {"ndcg10_sign": float(measured["sign"].mean()), "ndcg10_text": float(measured["text"].mean()),
                              "mean_text_bytes": float(np.mean(list(map(len, texts)))), "mean_sign_bytes": float(np.mean(list(map(len, messages)))),
                              "interval": ctx.metrics.paired_interval(measured["sign"], measured["text"], data.query_ids, data.groups)}
    return actual, computed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repository", type=Path, required=True, help=f"Published code checkout at {PIN}")
    ap.add_argument("--cache", type=Path, required=True, help="External input cache; may start empty")
    ap.add_argument("--output", type=Path, required=True, help="Fresh local output directory")
    ap.add_argument("--model-dir", type=Path, help="Optional pinned secondary model snapshot")
    ap.add_argument("--wire-tokenizer", type=Path, help="Optional original wire tokenizer snapshot")
    args = ap.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    retrieval = args.repository / "retrieval"
    sys.path[:0] = [str(retrieval), str(retrieval / "transfer")]
    import argparse as ns
    import arguana, benchmarks, metrics, model, study
    ctx = ns.Namespace(arg=arguana, bench=benchmarks, metrics=metrics, model=model, study=study)
    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer
    protocol = read(HERE / "protocol.json")
    expected = read(HERE / "frozen_digests.json")
    args.cache.mkdir(parents=True, exist_ok=True)
    mod_path = args.model_dir or args.cache / "static_encoder"
    wire_path = args.wire_tokenizer or args.cache / "wire_tokenizer"
    mf = {"0_StaticEmbedding/model.safetensors": protocol["weights_sha256"], "0_StaticEmbedding/tokenizer.json": protocol["tokenizer_sha256"],
          "modules.json": protocol["modules_sha256"], "config_sentence_transformers.json": protocol["config_sha256"]}
    prepare_weights(arguana, mod_path, protocol["checkpoint"], protocol["revision"], mf)
    old = model.PROTOCOL["model"]
    names = ("config.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.json", "vocab.txt")
    prepare_weights(arguana, wire_path, old["name"], old["revision"], {n:old["files"][n] for n in names})
    args.output.mkdir(parents=True, exist_ok=False)
    require(read(mod_path / "config_sentence_transformers.json")["prompts"] == {}, "Unsupported prefixes")
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    encoder = SentenceTransformer(str(mod_path), device="cpu", local_files_only=True)
    encoder[0].tokenizer.enable_truncation(max_length=510)
    tokenizer = AutoTokenizer.from_pretrained(str(wire_path), local_files_only=True)
    arg_data, idf = prepare_arguana(ctx, args.cache, args.output)
    receipt = {"protocol_sha256": digest(HERE / "protocol.json"), "digest_reference_sha256": digest(HERE / "frozen_digests.json"),
               "public_runner_sha256": digest(Path(__file__)), "repository_reference": PIN, "python": platform.python_version(),
               "versions": {name:importlib.metadata.version(name) for name in ("numpy","torch","transformers","sentence-transformers","pyarrow","scikit-learn")},
               "domains": {}}
    for domain in ("arguana", "bright", "scifact"):
        if domain == "arguana":
            data = arg_data
        else:
            benchmarks.acquire(domain, args.cache, download=True)
            data = benchmarks.read_data(domain, args.cache)
        require([len(data.query_ids), len(data.doc_ids), len(data.groups)] == protocol["data"][domain], "Cohort inventory")
        print(f"{domain}: re-encoding {len(data.query_ids)} queries and {len(data.doc_ids)} documents", flush=True)
        with threadpool_limits(limits=5, user_api="blas"):
            actual, measured = from_inputs(ctx, data, idf, args.output / domain, encoder, tokenizer)
        mismatches = [key for key in expected[domain] if actual.get(key) != expected[domain][key]]
        receipt["domains"][domain] = {"queries": len(data.query_ids), "documents": len(data.doc_ids), "matching_packets": 3 * len(data.queries) if all(actual.get(k)==expected[domain][k] for k in ("text","sign256","sign384")) else None,
                                     "matching_top_tens": 4 * len(data.queries) if all(actual.get(k)==expected[domain][k] for k in ("top256_text","top256_sign","top384_text","top384_sign")) else None,
                                     "mismatches": mismatches, "digests": actual, "results": measured}
        (args.output/"replay_receipt.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf8")
        require(not mismatches, f"{domain} digests differed: {mismatches}. See the replay receipt.")
        print(f"{domain}: query order, all packets and all four ordered-ranking banks matched.", flush=True)
    print("Complete public-input rerun matched for all three datasets.", flush=True)


if __name__ == "__main__":
    main()
