"""Recompute revision calibration/decoder tables in the extracted S4 measurement package."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from collections import defaultdict
import numpy as np


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def near(x,y):
    if not np.allclose(x,y,rtol=1e-9,atol=1e-9):
        raise ValueError((x,y))


def recompute(root):
    manifest=json.loads((root/"SHA256.json").read_text())
    for rel,digest in manifest.items():
        if hashlib.sha256((root/rel).read_bytes()).hexdigest()!=digest:
            raise ValueError("Content mismatch: "+rel)
    response={"calibration":{}, "json":{}}
    seed=4756211
    for model in ("llama","qwen"):
        for tag in ("qa","nav"):
            rel=f"tables/{model}_calibration_{tag}"
            cell=rows(root/rel/"observations.csv")
            assert len(cell)==len({r["family"] for r in cell})==64 and {int(r["rank"]) for r in cell}=={512}
            d=np.array([float(r["common_den"]) for r in cell])
            assert min(d)>0
            draws=np.random.default_rng(seed).integers(0,64,(20000,64))
            check=json.loads((root/rel/"summary.json").read_text())
            values={}
            for metric in ("projection","quantized"):
                series={}
                for arm in ("canonical","generated"):
                    series[arm]=np.array([float(r[arm+"_"+metric]) for r in cell])
                    own_d=sum(float(r[arm+"_den"]) for r in cell)
                    near(100*series[arm].sum()/own_d,check["pooled_rse"][metric][arm]["rse_own_pct"])
                    near(100*series[arm].sum()/d.sum(),check["pooled_rse"][metric][arm]["rse_common_pct"])
                diff=series["generated"]-series["canonical"]
                interval=np.quantile(100*diff[draws].sum(axis=1)/d[draws].sum(axis=1),[.025,.975])
                near(interval,check["pooled_rse"][metric]["descriptive_95ci_pp"])
                values[metric]={"canonical_rse_pct":100*series["canonical"].sum()/d.sum(),
                    "generated_rse_pct":100*series["generated"].sum()/d.sum(),"delta_pp":100*diff.sum()/d.sum(),
                    "interval_pp":interval.tolist()}
            response["calibration"][model+"_"+tag]=values
    cell=rows(root/"tables/json/observations.csv")
    check=json.loads((root/"tables/json/summary.json").read_text())
    lookup={(r["channel"],r["mode"],r["family"]):r for r in cell}
    cases=sorted({r["family"] for r in cell})
    assert len(cell)==len(lookup)==384 and len(cases)==64
    draws=np.random.default_rng(seed).integers(0,64,(20000,64))
    vectors={}
    for ch in ("text","raw","pca"):
        response["json"][ch]={}
        for metric in ("format","route","strict","exact_map","abstains"):
            for arm in ("free","constrained"):
                v=np.array([int(lookup[ch,arm,k][metric]) for k in cases],dtype=int)
                assert set(v)<= {0,1}
                near(v.sum(),check["counts"][ch][metric][arm])
                vectors[ch,arm,metric]=v
            free, new=vectors[ch,"free",metric],vectors[ch,"constrained",metric]
            summary=check["counts"][ch][metric]
            near(int(((new==1)&(free==0)).sum()),summary["gained"])
            near(int(((new==0)&(free==1)).sum()),summary["lost"])
            response["json"][ch][metric]=[int(free.sum()),int(new.sum())]
    for ch in ("raw","pca"):
        for m in ("route","strict","exact_map"):
            free=vectors[ch,"free",m]-vectors["text","free",m]
            new=vectors[ch,"constrained",m]-vectors["text","constrained",m]
            target=check["contrast_changes"][ch][m]
            near([float(free.mean()),float(new.mean()),float((new-free).mean())],
                 [target["free_minus_text"],target["constrained_minus_text"],target["paired_change"]])
            near(np.quantile((new-free)[draws].mean(axis=1),[.025,.975]),target["descriptive_95ci"])
    # Verify ancillary calculations from the packet-hash and token coverage tables.
    agree=rows(root/"diagnostics/oracle_agreement/observations.csv")
    check=json.loads((root/"diagnostics/oracle_agreement/summary.json").read_text())
    counts=defaultdict(list)
    for r in agree:
        counts[r["model"],r["task"]].append(r["generated_sha256"]==r["oracle_sha256"])
    for (model,task),values in counts.items():
        assert len(values)==64 and sum(values)==check[model][task]["byte_identical_source_arrays"]
    coverage=rows(root/"diagnostics/token_coverage/family_coverage.csv")
    check=json.loads((root/"diagnostics/token_coverage/summary.json").read_text())
    sumsets=defaultdict(lambda:np.zeros(3))
    for r in coverage:
        sumsets[r["model"],r["task"],r["coverage"]]+=np.array([int(r["n"]),float(r["error_squared_sum"]),float(r["den_squared_sum"])])
    for (model,task,group),(n,e,d) in sumsets.items():
        near(100*e/d,check[model][task]["rse_pct_by_coverage"][group])
        if group=="unseen":
            near(n,check[model][task]["unseen_positions"])
    print(json.dumps(response,indent=2,allow_nan=False))
    return response


if __name__=="__main__":
    recompute(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
