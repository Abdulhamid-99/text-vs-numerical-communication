"""Reviewer-requested analyses of recorded measurements. No model inference."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import beta


HERE = Path(__file__).resolve().parent
TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+")
DATASETS = ("ArguAna", "BRIGHT Biology", "SciFact")
REPS = 20000
SEED = 241130


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_lines(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_csv(path, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    save_text(path, buf.getvalue())


def save_text(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    os.replace(tmp, path)


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def pca_rows(code):
    fields = ("model", "task", "family_id")
    with ZipFile(code / "state_replay/observations.zip") as z:
        scored = [json.loads(line) for line in z.open("graded_actual.jsonl")]
    graded = {}
    for row in scored:
        if row["condition"] != "pca_generated":
            continue
        key = tuple(row[k] for k in fields)
        checked(key not in graded and row["execution_kind"] == "actual" and
                row["execution_status"] == "completed" and row["source_status"] == "valid",
                f"Missing, duplicated or uncompleted PCA response {key}")
        graded[key] = int(row["score_original"]["success"])
    with ZipFile(code / "evidence/Supplement_S2.zip") as z:
        fidelity = list(csv.DictReader(io.TextIOWrapper(
            z.open("pca_heldout_fidelity_by_family.csv"), encoding="utf-8")))
    outputs = []
    for row in fidelity:
        key = tuple(row[k] for k in fields)
        rse = float(row["centered_rse_after_packet_quantization"])
        sse = float(row["squared_error_after_packet_quantization"])
        denominator = float(row["squared_source_centered_about_frozen_calibration_mean"])
        checked(math.isclose(sse / denominator, rse, rel_tol=2e-14), f"RSE mismatch {key}")
        outputs.append(dict(zip(fields, key), success=graded.pop(key), rse_pct=100*rse))
    checked(not graded and len(outputs) == 256, "PCA family key sets differ")
    return outputs


def cp975(s, n):
    # Two separate 97.5% intervals yield at least 95% joint coverage per cell.
    tail = 0.0125
    lo = 0.0 if s == 0 else float(beta.ppf(tail, s, n-s+1))
    hi = 1.0 if s == n else float(beta.ppf(1-tail, s+1, n-s))
    return lo, hi


def summarize_pca(rows):
    results = []
    for model, task in sorted({(row["model"], row["task"]) for row in rows}):
        cell = [r for r in rows if (r["model"], r["task"]) == (model, task)]
        checked(len(cell) == 64, "Incomplete PCA cell")
        x = np.array([r["rse_pct"] for r in cell])
        success = np.array([r["success"] for r in cell], dtype=bool)
        cutoff = float(np.median(x))
        lower = x <= cutoff
        low_n, high_n = int(lower.sum()), int((~lower).sum())
        low_success = int(success[lower].sum())
        high_success = int(success[~lower].sum())
        lo0, hi0 = cp975(low_success, low_n)
        lo1, hi1 = cp975(high_success, high_n)
        groups = {"success": x[success], "fail": x[~success]}
        pair_errors = groups["fail"][:, None] - groups["success"][None, :]
        concordance = float(np.mean((pair_errors > 0) + 0.5 * (pair_errors == 0)))
        result = dict(model=model, task=task, n=len(cell), success_n=int(success.sum()),
                      fail_n=int((~success).sum()), rse_cutoff_pct=cutoff,
                      lower_n=low_n, higher_n=high_n, lower_success_n=low_success,
                      higher_success_n=high_success, success_delta=high_success/high_n-low_success/low_n,
                      ci_low=lo1-hi0, ci_high=hi1-lo0,
                      probability_failure_has_larger_rse=concordance)
        for name, vals in groups.items():
            result.update({f"median_{name}_pct": float(np.median(vals)),
                           f"min_{name}_pct": float(vals.min()), f"max_{name}_pct": float(vals.max())})
        results.append(result)
    checked(len(results) == 4, "Expected Qwen and Llama on two tasks")
    return results


def lexical_features(text, idf):
    words = TOKEN.findall(text.lower())
    checked(bool(words), "Source query has no words recognized by the lexical tokenizer")
    counts = [idf["df"].get(term, 0) for term in words]
    mean_idf = math.fsum(1+math.log((idf["N"]+1)/(df+1)) for df in counts) / len(counts)
    return dict(word_count=len(text.split()), idf=mean_idf,
                coverage=sum(df > 0 for df in counts)/len(counts))


def component_mapping(groups):
    mapping = {}
    for index, group in enumerate(groups):
        for qid in group:
            checked(str(qid) not in mapping, f"Duplicated cluster assignment {qid}")
            mapping[str(qid)] = index
    return mapping


def retrieval_rows(code, arguana, transfers):
    arun = arguana / "run_merged_cached_len_v2"
    source_query_path = arguana / "data/queries.jsonl"
    aq = json_lines(source_query_path)
    split = json_file(arun / "data_split.json")
    checked(split["source_files"]["queries.jsonl"] == file_hash(source_query_path), "ArguAna query hash")
    idf = json_file(arun / "idf_final.json")
    checked(idf["N"] == len(split["fit_corpus"]) == 5055, "Unexpected IDF corpus")
    dev = split["dev"]
    test = split["test"]
    checked(len(set(dev)) == 412 and len(set(test)) == 989 and not set(dev)&set(test), "Split overlap/count")
    checked([aq[i]["_id"] for i in dev] == json_file(arun / "dev_ids.json") and
            [aq[i]["_id"] for i in test] == json_file(arun / "test_ids.json"), "ArguAna ID mapping")
    dev_features = [lexical_features(aq[i]["text"], idf) for i in dev]
    with (code / "retrieval/replay/observations.csv").open(newline="") as f:
        gold = list(csv.DictReader(f))
    checked([int(r["query_row"]) for r in gold] == test, "ArguAna order")
    collected = []
    used = [source_query_path, arun / "data_split.json", arun / "idf_final.json",
            arun / "dev_ids.json", arun / "test_ids.json", code / "retrieval/replay/observations.csv",
            code / "retrieval/secondary/routing_inputs.npz", code / "evidence/Supplement_S3.zip"]
    with np.load(code / "retrieval/secondary/routing_inputs.npz") as routes, \
            ZipFile(code / "evidence/Supplement_S3.zip") as z:
        with np.load(io.BytesIO(z.read("arguana/test_metrics.npz"))) as arr:
            numeric = arr["raw_r384_b1"][:, 2]
            text = arr["text_lead_keywords_tokens_64_hybrid"][:, 2]
        cluster_pairs = set()
        for pos, (idx, rec) in enumerate(zip(test, gold, strict=True)):
            cluster_pairs.add((split["query_component_ids"][str(idx)], int(rec["component"])))
            for s, expected in [("sign_hit", numeric[pos]), ("text_hit", text[pos])]:
                rank = int(rec[s])
                reconstructed = 1/math.log2(1+rank) if rank else 0
                checked(abs(reconstructed - expected) < 1e-12, f"ArguAna rank mismatch {idx}")
            collected.append(dict(dataset=DATASETS[0], query_id=aq[idx]["_id"],
                                  component=int(rec["component"]), **lexical_features(aq[idx]["text"], idf),
                                  full_bytes=int(routes["arguana_full_bytes"][pos]), sign_ndcg=numeric[pos],
                                  text_ndcg=text[pos], sign_bytes=int(rec["sign_bytes"]), text_bytes=int(rec["text_bytes"])))
        checked(len(cluster_pairs) == len(set(x[0] for x in cluster_pairs)) ==
                len(set(x[1] for x in cluster_pairs)) == 122, "ArguAna group alignment")
        for dataset, key, nc, tc in [(DATASETS[1], "bright", "numeric_primary", "prior_selected_text"),
                                      (DATASETS[2], "scifact", "selected_numeric", "selected_text")]:
            base = transfers / f"{key}_replication"
            prepared = base / "prepared"
            run = base / "runs" / f"{key}_cached_len_v2"
            paths = []
            if key == "bright":
                paths = [prepared/"evaluator/query_ids.json", prepared/"sender/queries.json",
                         prepared/"evaluator/components.json"]
                ids = [str(v) for v in json_file(paths[0])]
                queries = json_file(paths[1])
                mapping = component_mapping(json_file(paths[2]))
            else:
                paths = [prepared/"sender/test_queries.jsonl", prepared/"evaluator/test_dependency_groups.json"]
                queries_in = json_lines(paths[0])
                ids = [str(q["id"]) for q in queries_in]
                queries = [q["text"] for q in queries_in]
                mapping = component_mapping(json_file(paths[1]))
            checked(set(mapping) == set(ids) and len(set(ids)) == len(queries), f"{key} IDs")
            metrics = {condition: np.load(io.BytesIO(z.read(f"{key}/metrics_{condition}.npy")))[:, 2]
                       for condition in [nc, tc]}
            selected = {nc: [], tc: []}
            for rec in json_lines(run/"per_query.jsonl"):
                if rec["condition"] in selected:
                    checked(rec["execution_status"] == "completed" and rec["query_id"] == rec["source_query_id"],
                            f"{key} row provenance")
                    selected[rec["condition"]].append(rec)
            for cond, records in selected.items():
                checked([str(rec["query_id"]) for rec in records] == ids, f"{key} query order")
                checked(np.allclose(metrics[cond], [rec["ndcg10"] for rec in records], rtol=0, atol=1e-12),
                        f"{key} archive metrics")
            for pos, qid in enumerate(ids):
                num, txt = selected[nc][pos], selected[tc][pos]
                full_bytes = int(routes[f"{key}_full_bytes"][pos])
                if "potential_full_bytes" in txt:
                    checked(full_bytes == txt["potential_full_bytes"], "full packet bytes")
                collected.append(dict(dataset=dataset, query_id=qid, component=mapping[qid],
                                      **lexical_features(queries[pos], idf), full_bytes=full_bytes,
                                      sign_ndcg=num["ndcg10"], text_ndcg=txt["ndcg10"],
                                      sign_bytes=num["wire_bytes"], text_bytes=txt["wire_bytes"]))
            used.extend([*paths, run/"per_query.jsonl"])
    checked(len(collected) == 1392 and all(r["sign_bytes"] == 56 and 0 < r["text_bytes"] <= 64
                                          for r in collected), "Missing queries or cap violations")
    return collected, dev_features, used


def strata_summary(data, dev):
    strata, interactions = [], []
    dev_length = float(np.median([r["word_count"] for r in dev]))
    dev_idf = float(np.median([r["idf"] for r in dev]))
    for i, dataset in enumerate(DATASETS):
        rows = [r for r in data if r["dataset"] == dataset]
        num = np.array([r["sign_ndcg"] for r in rows])
        txt = np.array([r["text_ndcg"] for r in rows])
        delta = num-txt
        groups, labels = np.unique([r["component"] for r in rows], return_inverse=True)
        ng = len(groups)
        checked((len(rows), ng) == [(989,122), (103,100), (300,247)][i], f"{dataset} complete groups")
        rng = np.random.default_rng(SEED+i)
        draws = rng.integers(0, ng, (REPS, ng))
        ratios = {}
        archive = {}
        for scheme, feature, cutoff in [
            ("development_length","word_count",dev_length),("development_idf","idf",dev_idf),
            ("full_packet_bytes","full_bytes",64.0),
            ("domain_length","word_count",float(np.median([r["word_count"] for r in rows]))),
            ("domain_idf","idf",float(np.median([r["idf"] for r in rows])))]:
            values = np.array([r[feature] for r in rows])
            for name, mask in [("lower",values <= cutoff), ("higher",values > cutoff)]:
                n = int(mask.sum())
                comp_count = np.bincount(labels[mask], minlength=ng)
                nc = int(np.count_nonzero(comp_count))
                shell = dict(dataset=dataset, scheme=scheme, group=name, cutoff=cutoff, n=n, components=nc)
                means = {field: float(np.mean([r[field] for r, keep in zip(rows, mask) if keep])) if n else None
                         for field in ["sign_ndcg", "text_ndcg", "sign_bytes", "text_bytes", "coverage"]}
                means["mean_coverage"] = means.pop("coverage")
                mean_delta = float(delta[mask].mean()) if n else None
                interval = [None,None]
                if nc >= 5:
                    summed = np.bincount(labels[mask], weights=delta[mask], minlength=ng)
                    nboot = np.sum(comp_count[draws], axis=1)
                    means_b = np.divide(np.sum(summed[draws],axis=1), nboot,
                                        out=np.full(REPS,np.nan), where=nboot>0)
                    ratios[name] = means_b
                    interval = np.nanquantile(means_b,[.025,.975]).tolist()
                    valid = int(np.isfinite(means_b).sum())
                else:
                    ratios.pop(name, None)
                    valid = 0
                archive[name] = (mean_delta,nc)
                strata.append(dict(**shell, **means, delta=mean_delta, ci_low=interval[0],
                                   ci_high=interval[1], valid_bootstrap=valid))
            lower, higher = [archive[k] for k in ("lower","higher")]
            calced = higher[0]-lower[0] if lower[1] and higher[1] else None
            interval = [None,None]
            valid = 0
            if len(ratios) == 2:
                diff = ratios["higher"]-ratios["lower"]
                valid = int(np.isfinite(diff).sum())
                interval = np.nanquantile(diff,[.025,.975]).tolist()
            interactions.append(dict(dataset=dataset,scheme=scheme,cutoff=cutoff,
                                     higher_minus_lower_delta=calced,ci_low=interval[0],
                                     ci_high=interval[1],valid_bootstrap=valid))
    return strata, interactions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--arguana", required=True, type=Path, help="Original semantic_retrieval archive")
    parser.add_argument("--transfers", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    families = pca_rows(args.code)
    pca = summarize_pca(families)
    queries, dev, paths = retrieval_rows(args.code, args.arguana, args.transfers)
    strata, interactions = strata_summary(queries, dev)
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    for filename, rows in [("pca_families.csv",families),("pca_summary.csv",pca),
                           ("retrieval_queries.csv",queries),("retrieval_development_features.csv",dev),
                           ("retrieval_strata.csv",strata),("retrieval_interactions.csv",interactions)]:
        save_csv(output/filename, rows)
    paths += [args.code/"state_replay/observations.zip", args.code/"evidence/Supplement_S2.zip"]
    roots = [("code",args.code),("arguana",args.arguana),("transfers",args.transfers)]
    checksums = {}
    for path in paths:
        for key, root in roots:
            if path.is_relative_to(root):
                checksums[f"{key}/{path.relative_to(root).as_posix()}"] = file_hash(path)
                break
    receipt = dict(protocol_sha256=file_hash(HERE/"protocol.txt"), script_sha256=file_hash(Path(__file__)),
                   seed=SEED, cluster_bootstrap_replicates=REPS, input_files=checksums,
                   pca_families=len(families), retrieval_queries=len(queries), development_queries=len(dev))
    save_text(output/"run_receipt.json", json.dumps(receipt,indent=2)+"\n")


if __name__ == "__main__":
    main()
