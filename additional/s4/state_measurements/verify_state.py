"""Regenerate post-review state summaries and paired statistics from per-family observations."""
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
from paired_analysis import paired_binary

ROOT = Path(__file__).resolve().parent


def same(left, right):
    if isinstance(right, float):
        return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)
    if isinstance(right, list):
        return isinstance(left,list) and len(left)==len(right) and all(same(a,b) for a,b in zip(left,right))
    if isinstance(right, dict):
        return isinstance(left,dict) and left.keys()==right.keys() and all(same(left[k],v) for k,v in right.items())
    return left==right


def read_rows(model):
    with (ROOT/model/"paired_families.csv").open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        assert r["model"]==model
        for k,value in r.copy().items():
            if k in ("no_message","text_success","adaptive_success") or k.endswith(("_high","_low","_admitted")):
                if value not in ("True","False"):
                    raise ValueError("Missing or invalid observed binary outcome")
                r[k]=value=="True"
            elif k.endswith(("_bits","_bytes","_rank")) or k=="cap":
                r[k]=int(value)
        for p in ("text","adaptive","int4","int8"):
            assert r[p+"_bytes"]*8==r[p+"_bits"]
        for p in ("int4","int8"):
            assert r[p+"_admitted"]==(r[p+"_bits"]<=r["cap"])
            assert r[p+"_low"]==(r[p+"_high"] if r[p+"_admitted"] else r["no_message"])
        assert r["adaptive_bits"]<=r["cap"] and r["text_bits"]<=r["cap"]
        fixed="int4" if model=="qwen" else "int8"
        if r["adaptive_source"]=="recorded_pca":
            assert r["adaptive_rank"]==512 and r["adaptive_packet_sha256"]==r[fixed+"_packet_sha256"]
            assert r["adaptive_success"]==r[fixed+"_high"] and r["adaptive_bits"]==r[fixed+"_bits"]
        else:
            assert r["adaptive_source"]=="new" and 0<r["adaptive_rank"]<512
            assert r["adaptive_packet_sha256"]!=r[fixed+"_packet_sha256"]
    return rows


def verify():
    manifest=json.loads((ROOT/"manifest.json").read_text())
    for name,digest in manifest.items():
        assert sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    n_total=0
    for model in ("qwen","llama"):
        rows=read_rows(model)
        assert len(rows)==len({r["family_id"] for r in rows})==128
        summary=json.loads((ROOT/model/"summary.json").read_text())
        contrasts=json.loads((ROOT/model/"paired_contrasts.json").read_text())
        assert len(summary)==2 and len(contrasts)==16
        fixed="int4" if model=="qwen" else "int8"
        for report in summary:
            task=report["task"]
            selected=[r for r in rows if r["task"]==task]
            assert len(selected)==64
            n_total+=len(selected)
            ours={"model":model,"task":task,"fixed_precision":fixed,
                "adaptive_ranks":dict(Counter(str(r["adaptive_rank"]) for r in selected)),
                "adaptive_mean_bits":mean(r["adaptive_bits"] for r in selected),
                "text_mean_bits":mean(r["text_bits"] for r in selected),
                "adaptive_success":sum(r["adaptive_success"] for r in selected),
                "text_success":sum(r["text_success"] for r in selected),
                "adaptive_admitted":sum(r["adaptive_rank"]>0 for r in selected),
                "changed_adaptive_calls":sum(r["adaptive_source"]=="new" for r in selected)}
            for p in ("int4","int8"):
                ours[p]={k:sum(r[p+"_"+k] for r in selected) for k in ("high","low","admitted")}
                ours[p]["mean_offered_bits"]=mean(r[p+"_bits"] for r in selected)
                ours[p]["mean_sent_low_bits"]=mean(r[p+"_bits"]*r[p+"_admitted"] for r in selected)
            assert same(ours,report),task
            fids=[r["family_id"] for r in selected]
            strata={r["family_id"]:r["stratum"] for r in selected}
            for contrast in [c for c in contrasts if c["task"]==task]:
                left,right=contrast["left"],contrast["right"]
                mappings=[{r["family_id"]:r[k] for r in selected} for k in (left,right)]
                res=paired_binary(*mappings,expected_family_ids=fids,strata=strata)
                assert same({"model":model,"task":task,"left":left,"right":right,**res},contrast),(left,right)
    print(f"Verified {n_total} paired model/task/family observations, four summaries and 32 paired contrasts.")


if __name__=="__main__":
    verify()
