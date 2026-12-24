"""Pair coefficient codecs within family, and replay both development caps for each model.

Pure Python. Input may be Round 1 Supplement_S4.zip or its state_measurements.zip.
With --check, reproduce and compare the JSON without writing anything.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
STATE_SHA256 = "84e862f760c5cb0421cb4a4d981525767157df41fa06e3e670df1684ce7ae1a4"
TASKS = {"QA": "private_multidocument_qa_v1", "navigation": "private_planned_navigation_v1"}
MODELS = ("qwen", "llama")
CODECS = ("int4", "int8")


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_inputs(path):
    raw = path.read_bytes()
    with ZipFile(io.BytesIO(raw)) as z:
        if "state_measurements.zip" in z.namelist():
            raw = z.read("state_measurements.zip")
    checked(digest(raw) == STATE_SHA256, "Unexpected state measurements digest")
    records, source, previous = {}, {}, {}
    with ZipFile(io.BytesIO(raw)) as z:
        manifest = json.loads(z.read("manifest.json"))
        for name, sha in manifest.items():
            checked(digest(z.read(name)) == sha, f"Hash mismatch for {name}")
        settings = json.loads(z.read("execution_provenance.json"))["models"]
        for m in MODELS:
            cfg = settings[m]
            checked(cfg["weight_quantization"] == "int8" and not cfg["generation"]["do_sample"],
                    "Unexpected inference setting")
            file = f"{m}/paired_families.csv"
            source[file] = manifest[file]
            previous[m] = json.loads(z.read(f"{m}/paired_contrasts.json"))
            rows = list(csv.DictReader(io.StringIO(z.read(file).decode("utf-8"))))
            checked(len(rows) == 128, f"{m} has unexpected sample size")
            for r in rows:
                fid = r["family_id"]
                checked(r["model"] == m and (m, fid) not in records, "Duplicate or wrong model")
                for k in ("no_message", "text_success", *(p + s for p in CODECS
                            for s in ("_high", "_admitted", "_low"))):
                    r[k] = {"True": True, "False": False}[r[k]]
                for k in ("cap", "text_bits", *(p + s for p in CODECS for s in ("_bits", "_bytes"))):
                    r[k] = int(r[k])
                checked(r["text_bits"] <= r["cap"], "Unexpected blocked native text")
                for p in CODECS:
                    fit = r[p + "_bits"] <= r["cap"]
                    checked(r[p + "_bits"] == 8 * r[p + "_bytes"], "Bit and byte counts disagree")
                    checked(r[p + "_admitted"] == fit and
                            r[p + "_low"] == (r[p + "_high"] if fit else r["no_message"]),
                            f"Native Low replay mismatch for {m}, {fid}, {p}")
                checked(r["int4_bits"] < r["int8_bits"], "Unexpected packet size ordering")
                records[m, fid] = r
    return records, source, previous


def counts(pairs):
    pairs = list(pairs)
    return dict(n=len(pairs), both_success=sum(a and b for a, b in pairs),
                int4_only=sum(a and not b for a, b in pairs),
                int8_only=sum(b and not a for a, b in pairs),
                neither_success=sum(not a and not b for a, b in pairs))


def condition(rows, cap):
    strata = {"both_admitted": [], "only_int4_admitted": [], "neither_admitted": []}
    scored = []
    for r in rows:
        fits = [cap is None or r[p + "_bits"] <= cap for p in CODECS]
        score = tuple(r[p + "_high"] if f else r["no_message"] for p, f in zip(CODECS, fits))
        group = "both_admitted" if all(fits) else "only_int4_admitted" if fits[0] else "neither_admitted"
        strata[group].append(score)
        scored.append(score)
    codecs = {}
    for j, p in enumerate(CODECS):
        admitted = [r for r in rows if cap is None or r[p + "_bits"] <= cap]
        blocked = [r for r in rows if cap is not None and r[p + "_bits"] > cap]
        through = sum(r[p + "_high"] for r in admitted)
        fallback = sum(r["no_message"] for r in blocked)
        checked(through + fallback == sum(s[j] for s in scored), "Score decomposition")
        codecs[p] = dict(admitted=len(admitted), success_when_admitted=through,
                         blocked=len(blocked), success_via_no_message=fallback,
                         total_success=through + fallback,
                         mean_offered_bytes=mean(r[p + "_bytes"] for r in rows))
    full = counts(scored)
    sub = {k: counts(v) for k, v in strata.items()}
    for k in full:
        checked(full[k] == sum(v[k] for v in sub.values()), "Pair decomposition")
    return dict(cap_bits=cap, codecs=codecs, paired=full, paired_by_admission=sub,
                int4_minus_int8_pp=100 * (full["int4_only"] - full["int8_only"]) / full["n"])


def generate(path):
    records, source, previous = read_inputs(path)
    original, common, across = [], [], []
    for task, t in TASKS.items():
        cases = {m: {fid: r for (model, fid), r in records.items() if model == m and r["task"] == t}
                 for m in MODELS}
        checked(len(cases["qwen"]) == 64 and cases["qwen"].keys() == cases["llama"].keys(),
                f"Family pairing failed for {task}")
        caps = {}
        for m in MODELS:
            rows = list(cases[m].values())
            cap_values = {r["cap"] for r in rows}
            checked(len(cap_values) == 1, "Varying cap within native cell")
            caps[m] = cap_values.pop()
            for regime, cap in (("High", None), ("Low", caps[m])):
                row = condition(rows, cap)
                # Same family-level contrast as S4 with the sign reversed to int4 minus int8.
                ref, = (x for x in previous[m] if x["task"] == t and
                        x["left"] == f"int8_{regime.lower()}" and x["right"] == f"int4_{regime.lower()}")
                c = row["paired"]
                checked((c["int4_only"], c["int8_only"], c["both_success"], c["neither_success"]) ==
                        (ref["n01"], ref["n10"], ref["n11"], ref["n00"]), "S4 discordance mismatch")
                checked(ref["confidence"] == 0.95 and not ref["intervals_are_multiplicity_adjusted"],
                        "Unexpected S4 uncertainty definition")
                row["s4_pointwise_95_interval_pp"] = [-100 * x for x in reversed(ref["difference_ci"])]
                original.append(dict(model=m, task=task, regime=regime, **row))
        for owner in MODELS:  # use both existing cutoffs without looking at outcomes
            cap = caps[owner]
            for m in MODELS:
                rows = list(cases[m].values())
                checked(all(r["text_bits"] <= cap for r in rows), "Text comparison would need fallback")
                common.append(dict(task=task, model=m, cap_from_model=owner,
                                   text_success=sum(r["text_success"] for r in rows),
                                   **condition(rows, cap)))
            for p in CODECS:
                adm = [(q[p + "_bits"] <= cap, cases["llama"][fid][p + "_bits"] <= cap)
                       for fid, q in cases["qwen"].items()]
                across.append(dict(task=task, cap_bits=cap, codec=p, n=len(adm),
                                   both_admitted=sum(q and l for q, l in adm),
                                   qwen_only=sum(q and not l for q, l in adm),
                                   llama_only=sum(l and not q for q, l in adm),
                                   neither_admitted=sum(not q and not l for q, l in adm)))
    return dict(input_state_measurements_sha256=STATE_SHA256, family_table_sha256=source,
                comparison="All paired outcome contrasts are int4 minus int8. Cap units are bits.",
                original_budgets=original, common_task_caps=common,
                same_family_cross_model_admission=across)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="S4 or its state_measurements.zip member")
    parser.add_argument("--output", type=Path, default=HERE / "precision_results.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    expected = generate(args.input)
    if args.check:
        checked(expected == json.loads(args.output.read_bytes()), "Results do not reproduce")
        print("PASS: 8 original contrasts, 8 common-cap model cells, 8 paired admission comparisons")
    else:
        args.output.write_bytes((json.dumps(expected, indent=2, allow_nan=False) + "\n").encode())
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
