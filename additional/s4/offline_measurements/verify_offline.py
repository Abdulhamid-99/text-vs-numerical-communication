"""Independent check of R1.6 and R1.10 using archived responses, rankings and packets."""

import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path
import re
from statistics import mean, median
import zipfile

import numpy as np


HERE = Path(__file__).resolve().parent
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+")


def read_json(p):
    return json.loads(p.read_bytes())


def read_jsonl(p):
    with p.open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def close(a, b, context):
    if not math.isclose(float(a), float(b), rel_tol=1e-11, abs_tol=1e-12):
        raise AssertionError(f"{context}: {a} differs from {b}")


def key(v):
    return v["model"], v["task"], v["family_id"]


def binomial_interval(k, n):
    # Invert the binomial tails independently of the analyst's beta-quantile implementation.
    def invert(a, b, increasing):
        lower, upper = 0.0, 1.0
        for _ in range(60):
            p = (lower + upper) / 2
            tail = sum(math.comb(n, x) * p ** x * (1 - p) ** (n - x) for x in range(a, b + 1))
            if (tail < 0.0125) == increasing:
                lower = p
            else:
                upper = p
        return (lower + upper) / 2
    return (0 if k == 0 else invert(k, n, True), 1 if k == n else invert(0, k, False))


def verify_reconstruction(code):
    with zipfile.ZipFile(code / "evidence/Supplement_S2.zip") as z:
        rows = list(csv.DictReader(io.TextIOWrapper(z.open("pca_heldout_fidelity_by_family.csv"))))
    with zipfile.ZipFile(code / "state_replay/observations.zip") as z:
        actual = [json.loads(line) for line in z.open("graded_actual.jsonl")]
    chosen = [v for v in actual if v["condition"] == "pca_generated"]
    records = {key(v): v for v in chosen}
    assert len(chosen) == len(records) == len(rows) == 256
    assert set(records) == {key(r) for r in rows}
    grouped = defaultdict(lambda: defaultdict(list))
    for r in rows:
        v = records[key(r)]
        assert (v["execution_status"], v["execution_kind"], v["source_status"]) == ("completed", "actual", "valid")
        assert type(v["score_original"]["success"]) is bool
        error = float(r["squared_error_after_packet_quantization"]) / float(r["squared_source_centered_about_frozen_calibration_mean"])
        close(error, r["centered_rse_after_packet_quantization"], key(r))
        grouped[(r["model"], r["task"])][v["score_original"]["success"]].append(100 * error)
    result = []
    family_results = []
    for (model, task), bins in sorted(grouped.items()):
        ok, bad = bins[True], bins[False]
        assert len(ok) + len(bad) == 64
        probability_lower = sum(1 if a < b else 0.5 if a == b else 0 for a in ok for b in bad) / (len(ok) * len(bad))
        cut = median(ok + bad)
        counts = []
        successes = []
        for is_high in (False, True):
            counts.append(sum((d > cut) == is_high for d in ok + bad))
            successes.append(sum((d > cut) == is_high for d in ok))
        low_ci, high_ci = [binomial_interval(k, n) for k, n in zip(successes, counts)]
        result.append(dict(model=model, task=task, success_n=len(ok), fail_n=len(bad), n=len(ok + bad),
                           median_success_pct=median(ok), median_fail_pct=median(bad), probability_lower=probability_lower,
                           min_success_pct=min(ok), max_success_pct=max(ok), min_fail_pct=min(bad), max_fail_pct=max(bad),
                           rse_cutoff_pct=cut, lower_n=counts[0], higher_n=counts[1],
                           lower_success_n=successes[0], higher_success_n=successes[1],
                           success_delta=successes[1] / counts[1] - successes[0] / counts[0],
                           ci_low=high_ci[0] - low_ci[1], ci_high=high_ci[1] - low_ci[0]))
    for r in rows:
        model, task, fid = key(r)
        q = 100 * float(r["squared_error_after_packet_quantization"]) / float(r["squared_source_centered_about_frozen_calibration_mean"])
        family_results.append(dict(model=model, task=task, family_id=fid, success=int(records[key(r)]["score_original"]["success"]), rse_pct=q))
    return result, family_results


def ndcg(docs, relevant):
    assert len(docs) == len(set(docs)) == 10 and relevant
    weights = [1 / math.log2(rank + 1) for rank in range(1, 11)]
    return sum(w for doc, w in zip(docs, weights) if doc in relevant) / sum(weights[:min(10, len(relevant))])


def arg_scores(code, root):
    data = root / "data"
    run = root / "run_merged_cached_len_v2"
    split = read_json(run / "data_split.json")
    for name, sha in split["source_files"].items():
        assert hashlib.sha256((data / name).read_bytes()).hexdigest() == sha
    corpus = [v["_id"] for v in read_jsonl(data / "corpus.jsonl")]
    queries = read_jsonl(data / "queries.jsonl")
    dev_ids, test_ids = [read_json(run / f"{s}_ids.json") for s in ("dev", "test")]
    assert len(dev_ids) == 412 and len(test_ids) == 989 and set(dev_ids).isdisjoint(test_ids)
    assert dev_ids == [queries[i]["_id"] for i in split["dev"]]
    assert test_ids == [queries[i]["_id"] for i in split["test"]]
    rel = defaultdict(set)
    with (data / "test.tsv").open() as f:
        for v in csv.DictReader(f, delimiter="\t"):
            if int(v["score"]) > 0:
                rel[v["query-id"]].add(v["corpus-id"])
    with (code / "retrieval/replay/observations.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["query_row"]) for r in rows] == split["test"]
    components = {}
    result = []
    for i, (v, qid) in enumerate(zip(rows, test_ids)):
        qrow = v["query_row"]
        comp = split["query_component_ids"][qrow]
        assert components.setdefault(comp, v["component"]) == v["component"]
        rec = dict(qid=qid, query=queries[int(qrow)]["text"], component=int(v["component"]))
        for channel, packet in (("sign", "raw_r384_b1"), ("text", "text_lead_keywords_tokens_64")):
            docs = [corpus[int(ix)] for ix in v[f"{channel}_top10"].split()]
            score = ndcg(docs, rel[qid])
            hit = next((i for i, doc in enumerate(docs, 1) if doc in rel[qid]), 0)
            assert hit == int(v[f"{channel}_hit"])
            size = (run / "test_packets" / packet / f"{i:05d}.bin").stat().st_size
            assert size == int(v[f"{channel}_bytes"])
            rec[channel] = score
            rec[f"{channel}_bytes"] = size
        result.append(rec)
    assert len(components) == len(set(components.values())) == 122
    return result, [queries[i]["text"] for i in split["dev"]], read_json(run / "idf_final.json")


def transfer_scores(archive, name):
    source = archive / (name + "_replication")
    run = source / "runs" / (name + "_cached_len_v2")
    prepared = source / "prepared"
    if name == "scifact":
        queries = {v["id"]: v["text"] for v in read_jsonl(prepared / "sender/test_queries.jsonl")}
        aliases = read_json(run / "receiver_id_aliases.json")
        qrels = read_json(prepared / "evaluator/test_qrels.json")
        components = read_json(prepared / "evaluator/test_dependency_groups.json")
        conditions = {"selected_numeric": "sign", "selected_text": "text"}
    else:
        ids = read_json(prepared / "evaluator/query_ids.json")
        queries = dict(zip(ids, read_json(prepared / "sender/queries.json"), strict=True))
        aliases = read_json(prepared / "receiver/aliases.json")
        qrels = read_json(prepared / "evaluator/qrels.json")
        components = read_json(prepared / "evaluator/components.json")
        conditions = {"numeric_primary": "sign", "prior_selected_text": "text"}
    assert len(set(aliases.values())) == len(aliases)
    component = {qid: i for i, group in enumerate(components) for qid in group}
    assert set(component) == set(queries) == set(qrels)
    positions = {qid: ix for ix, qid in enumerate(queries)}
    results = {qid: dict(qid=qid, query=q, component=component[qid]) for qid, q in queries.items()}
    for v in read_jsonl(run / "per_query.jsonl"):
        if v["condition"] not in conditions:
            continue
        flag = conditions[v["condition"]]
        qid = v["query_id"]
        assert qid == v["source_query_id"] and v["execution_status"] == "completed"
        expected = {aliases[d] for d, weight in qrels[qid].items() if weight > 0}
        score = ndcg(v["top10_aliases"], expected)
        close(score, v["ndcg10"], (name, qid, flag))
        ix = positions[qid]
        if name == "bright":
            packet = run / "packets" / ("numeric_primary" if flag == "sign" else "textpacket__lead_keywords__tokens") / f"{ix:03d}.bin"
            full_size = (run / "packets" / "full_shortest" / f"{ix:03d}.bin").stat().st_size
        else:
            packet = run / "packets" / f"{ix:03d}_{'numeric' if flag == 'sign' else 'text'}.bin"
            full_size = (run / "packets" / f"{ix:03d}_full.bin").stat().st_size
            assert full_size == v["potential_full_bytes"]
        size = packet.stat().st_size
        assert size == v["wire_bytes"] and flag not in results[qid]
        results[qid].update({flag: score, f"{flag}_bytes": size})
        results[qid]["full_bytes"] = full_size
    assert all("sign" in r and "text" in r for r in results.values())
    return list(results.values())


def features(query, idf):
    words = WORD.findall(query.lower())
    assert words
    n_oov = sum(w not in idf["df"] for w in words)
    mean_idf = mean(1 + math.log((idf["N"] + 1) / (idf["df"].get(w, 0) + 1)) for w in words)
    return len(query.split()), mean_idf, len(words), n_oov


def strata(rows, dev, idf):
    assert idf["N"] == 5055
    cutoff_length, cutoff_idf = (median(col) for col in list(zip(*(features(q, idf) for q in dev)))[:2])
    stats = []
    for name, dataset in rows.items():
        groups = defaultdict(list)
        details = [features(r["query"], idf) for r in dataset]
        domain_cuts = [median(col) for col in list(zip(*details))[:2]]
        cuts = {"development_length": cutoff_length, "development_idf": cutoff_idf,
                "domain_length": domain_cuts[0], "domain_idf": domain_cuts[1], "full_packet_bytes": 64}
        for r, (length, rarity, n_terms, oov) in zip(dataset, details):
            for axis, value in zip(cuts, [length, rarity, length, rarity, r["full_bytes"]], strict=True):
                val, cut = value, cuts[axis]
                groups[(axis, "high" if val > cut else "low")].append((r, n_terms, oov))
        for axis in cuts:
            for group in ("low", "high"):
                subsets = groups[(axis, group)]
                records = [v[0] for v in subsets]
                entry = dict(dataset=name, scheme=axis, group={"low":"lower", "high":"higher"}[group], cutoff=cuts[axis], n=len(records),
                             components=len({v["component"] for v in records}))
                if records:
                    for field, col in (("sign", "sign_ndcg"), ("text", "text_ndcg"), ("sign_bytes", "sign_bytes"), ("text_bytes", "text_bytes")):
                        entry[col] = mean(v[field] for v in records)
                    entry["delta"] = mean(v["sign"] - v["text"] for v in records)
                    entry["mean_coverage"] = mean(1 - o / n for _, n, o in subsets)
                stats.append(entry)
    return dict(length_words=cutoff_length, specificity=cutoff_idf), stats


def table_check(rows, file, keys, extra=()):
    with file.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    values = {tuple(r[k] for k in keys): r for r in records}
    assert len(values) == len(rows) == len(records)
    for row in rows:
        key_values = tuple(row[k] for k in keys)
        v = values[key_values]
        for field, number in row.items():
            if field not in (*keys, *extra):
                close(number, v[field], (key_values, field))
        if "n" in row and row["n"] == 0:
            for field in ("delta", "text_ndcg", "sign_ndcg", "ci_low", "ci_high"):
                assert v[field] == ""
        if "components" in row and row["components"] < 5:
            assert v["ci_low"] == v["ci_high"] == ""


def verify_intervals_and_rows(by_dataset, summaries, dev, idf):
    raw_rows = []
    interaction_estimates = []
    for dataset_no, (name, rows) in enumerate(by_dataset.items()):
        component = np.array([r["component"] for r in rows], dtype=int)
        n_clusters = len(set(component))
        assert set(component) == set(range(n_clusters))
        seed = 241130 + dataset_no
        rng = np.random.default_rng(seed)
        reps = 20000
        # Frequency of each sampled component, instead of indexing pre-aggregated
        # cluster totals through a sampled index array in each stratum.
        counts = np.empty((reps, n_clusters), dtype=np.float64)
        for i, selected in enumerate(rng.integers(n_clusters, size=(reps, n_clusters))):
            counts[i, :] = np.bincount(selected, minlength=n_clusters)
        source = []
        for r in rows:
            length, rarity, terms, oov = features(r["query"], idf)
            x = dict(dataset=name, query_id=r["qid"], component=r["component"], word_count=length,
                     idf=rarity, coverage=1-oov/terms, full_bytes=r["full_bytes"], sign_ndcg=r["sign"],
                     text_ndcg=r["text"], sign_bytes=r["sign_bytes"], text_bytes=r["text_bytes"])
            source.append(x)
        raw_rows.extend(source)
        group_estimates = {}
        for rec in [r for r in summaries if r["dataset"] == name]:
            scheme, group, cut = rec["scheme"], rec["group"], rec["cutoff"]
            source_field = "full_bytes" if scheme == "full_packet_bytes" else "idf" if scheme.endswith("_idf") else "word_count"
            count, sums = np.zeros(n_clusters), np.zeros(n_clusters)
            for x in source:
                if (x[source_field] > cut) == (group == "higher"):
                    ix = x["component"]
                    count[ix] += 1
                    sums[ix] += x["sign_ndcg"] - x["text_ndcg"]
            if sum(count > 0) >= 5:
                totals = counts @ count
                distribution = np.divide(counts @ sums, totals, out=np.full(reps, np.nan), where=totals > 0)
                rec["ci_low"], rec["ci_high"] = map(float, np.nanpercentile(distribution, (2.5, 97.5)))
                rec["valid_bootstrap"] = int(np.isfinite(distribution).sum())
                group_estimates[(scheme, group)] = distribution
            else:
                rec["valid_bootstrap"] = 0
        for scheme in sorted({v["scheme"] for v in summaries if v["dataset"] == name}):
            both = {v["group"]: v for v in summaries if v["dataset"] == name and v["scheme"] == scheme}
            result = dict(dataset=name, scheme=scheme, cutoff=both["lower"]["cutoff"], valid_bootstrap=0)
            if both["lower"]["n"] and both["higher"]["n"]:
                result["higher_minus_lower_delta"] = both["higher"]["delta"] - both["lower"]["delta"]
            if (scheme, "lower") in group_estimates and (scheme, "higher") in group_estimates:
                samples = group_estimates[(scheme, "higher")] - group_estimates[(scheme, "lower")]
                result["ci_low"], result["ci_high"] = map(float, np.nanpercentile(samples, (2.5, 97.5)))
                result["valid_bootstrap"] = int(np.isfinite(samples).sum())
            interaction_estimates.append(result)
    with (HERE/"retrieval_development_features.csv").open() as f:
        exported = list(csv.DictReader(f))
    for i, (q, v) in enumerate(zip(dev, exported, strict=True)):
        length, rarity, n, oov = features(q, idf)
        for a, b in [(length, v["word_count"]), (rarity, v["idf"]), (1-oov/n, v["coverage"])]:
            close(a, b, ("development features", i))
    table_check(raw_rows, HERE / "retrieval_queries.csv", ("dataset", "query_id"))
    table_check(interaction_estimates, HERE / "retrieval_interactions.csv", ("dataset", "scheme"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--arguana", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transfer", type=Path, required=True)
    parser.add_argument("--compare", action="store_true", help="Require and check the two exported analyst tables")
    args = parser.parse_args()
    code = args.code
    pca, families = verify_reconstruction(code)
    arg, dev, idf = arg_scores(code, args.arguana)
    policy_rows = read_json(args.transfer / "policy_cached_len_v2/controls.json")
    for r, p in zip(arg, policy_rows, strict=True):
        r["full_bytes"] = p["full_query_smallest"]
        assert p["identical_numeric_packet"] and p["binary"] == r["sign_bytes"]
    all_scores = {"ArguAna": arg, "BRIGHT Biology": transfer_scores(args.transfer, "bright"), "SciFact": transfer_scores(args.transfer, "scifact")}
    cuts, groups = strata(all_scores, dev, idf)
    counts = {name: len(v) for name, v in all_scores.items()}
    assert counts == {"ArguAna": 989, "BRIGHT Biology": 103, "SciFact": 300}
    audit = dict(n_source_rankings_and_packet_sizes_verified=2 * sum(counts.values()),
                 sample_sizes=counts, n_pca_families_verified=256, aggregation="Independent computation from raw qrels, ranked documents, serialized packets, graded actual receiver rows and sum-of-squares primitives",
                 dev_median_cuts=cuts, by_family=pca, by_query=groups)
    if args.compare:
        verify_intervals_and_rows(all_scores, groups, dev, idf)
        table_check(families, HERE / "pca_families.csv", ("model", "task", "family_id"))
        table_check(pca, HERE / "pca_summary.csv", ("model", "task"), ("probability_lower",))
        table_check(groups, HERE / "retrieval_strata.csv", ("dataset", "scheme", "group"))
        audit["exported_tables_checked"] = ["pca_families.csv", "pca_summary.csv", "retrieval_development_features.csv",
                                            "retrieval_queries.csv", "retrieval_strata.csv", "retrieval_interactions.csv"]
        audit["bootstrap_verification"] = "Reproduced component-level 20,000-resample stratum and interaction percentile intervals using component multiplicity matrix arithmetic."
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / "verification.json"
    output.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(output, counts, cuts)


if __name__ == "__main__":
    main()
