"""CPU-only scoring. The score/outcome files are unavailable to either model."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def readlines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)


def verified_rows(run):
    rows = list((run/"records").glob("*.json"))
    status = read(run/"status.json")
    assert status["state"] == "complete" and status["planned"] == status["completed"] == len(rows) == 64
    assert {p.name:sha(p) for p in rows} == status["record_sha256"]
    return [read(p) for p in sorted(rows)]


def table(path, rows):
    tmp = path.with_suffix(".partial")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def interval(samples):
    return np.quantile(samples,[0.025, 0.975]).tolist()


def analyze_json(args):
    from analyze_study import task_response, task_scores
    from private_tasks import NAV_TASK, agent_view
    from navigation_agent import attach_task_response
    fam = {f["family_id"]:f for f in read(args.state / "frozen/heldout/private_families.json")["families"] if f["task"] == NAV_TASK}
    assert len(fam) == 64
    items, summary, anchors = [], {}, {}
    for channel in ("text","raw","pca"):
        historical = args.archive / ("qwen_" + channel + "_receiver") / "runtime/stage/rows.jsonl"
        manifest = read(args.archive/"artifact_manifest.json")["files"]
        assert sha(historical) == manifest[historical.relative_to(args.archive).as_posix()]["sha256"]
        original = {r["family_id"]:r for r in readlines(historical) if r["task"] == NAV_TASK and r["condition"] == channel + "_generated"}
        new = {} if args.baseline else {r["family_id"]:r for r in verified_rows(args.runs / ("qwen_json_"+channel))}
        assert set(original) == set(fam) and (args.baseline or set(new) == set(original))
        if not args.baseline:
            anchors[channel] = {fid: r["free_anchor_output_ids"] == original[fid]["result"]["output_ids"]
                                for fid,r in new.items() if "free_anchor_output_ids" in r}
            assert set(anchors[channel]) == set(sorted(fam)[::16]) and all(anchors[channel].values()), (
                "Unconstrained anchor replay differs from historical. Rerun all free cases before interpreting decoder contrasts.",
                anchors[channel])
        for fid in sorted(fam):
            result = original[fid]["result"]
            outcomes = [("free", result)]
            if not args.baseline:
                constrained = new[fid]["result"]
                for key in ["receiver_input_ids","injections","packet_sha256","wire_bits"]:
                    if key == "injections":
                        original_inj = [(x["positions"],x["decoded_array_sha256"],x["applied_array_sha256"]) for x in result[key]]
                        new_inj = [(x["positions"],x["decoded_array_sha256"],x["applied_array_sha256"]) for x in constrained[key]]
                        assert original_inj == new_inj, (fid,channel,key)
                    else:
                        assert result[key] == constrained[key], (fid,channel,key)
                outcomes.append(("constrained",attach_task_response(agent_view(fam[fid]["episodes"]["original"],"B"), constrained)))
            for mode, response in outcomes:
                adapted = task_response(fam[fid], response)
                score = task_scores(fam[fid],adapted)["original"]
                items.append({"family":fid, "mode":mode, "channel":channel, "packet_bits":int(result["wire_bits"]),
                              "format":int(adapted["model_map_strict_format"]), "route":int(score["success"]),
                              "strict":int(score["strict_success"]), "exact_map":int(adapted["map_exact_original"]),
                              "abstains":int(response["answer"].strip().upper() == "UNKNOWN")})
    metrics = ["format","route","strict","exact_map","abstains"]
    mapping = {(r["channel"],r["mode"],r["family"]):r for r in items}
    def vector(ch, mode, m):
        return np.array([mapping[ch,mode,f][m] for f in sorted(fam)])
    for ch in ("text","raw","pca"):
        summary[ch] = {}
        for m in metrics:
            old = vector(ch,"free",m)
            summary[ch][m] = {"free":int(old.sum())}
            if not args.baseline:
                new = vector(ch,"constrained",m)
                summary[ch][m].update(constrained=int(new.sum()), gained=int(((new==1)&(old==0)).sum()),
                                      lost=int(((new==0)&(old==1)).sum()))
    for ch,historic in [("text",(61,9,60)),("raw",(62,16,59)),("pca",(62,10,59))]:
        assert tuple(summary[ch][m]["free"] for m in ("route","strict","exact_map")) == historic
    rng=np.random.default_rng(4756211)
    draws=rng.integers(0,64,size=(20000,64))
    effects = {}
    if not args.baseline:
        for ch in ["raw","pca"]:
            effects[ch] = {}
            for m in ["route","strict","exact_map"]:
                old = vector(ch,"free",m)-vector("text","free",m)
                new = vector(ch,"constrained",m)-vector("text","constrained",m)
                effects[ch][m] = {"free_minus_text":float(old.mean()), "constrained_minus_text":float(new.mean()),
                                  "paired_change":float((new-old).mean()), "descriptive_95ci":interval((new-old)[draws].mean(axis=1))}
    write(args.output/"summary.json",{"families":64,"baseline_only":args.baseline,"counts":summary,
                                      "unconstrained_reexecution_output_id_matches":anchors,"contrast_changes":effects})
    table(args.output/"observations.csv",items)


def analyze_calibration(args):
    from calibrate_probe import fit_pca
    from budgetfair.comm.pca_packet import encode_projected, load_asset, reconstruct
    from private_tasks import QA_TASK, NAV_TASK
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(max(1,args.threads))
    task = QA_TASK if args.task == "qa" else NAV_TASK
    protocol = read(args.state/"frozen/plan/protocol.json")["models"][args.model]
    src_manifest = read(args.archive/"artifact_manifest.json")["files"]
    def sealed(path):
        assert sha(path) == src_manifest[path.relative_to(args.archive).as_posix()]["sha256"]
    cases = args.archive/(args.model+"_sender")/"runtime/stage"
    sealed(cases/"encodings.jsonl")
    held = [r for r in readlines(cases/"encodings.jsonl") if r["task"] == task and r["kind"] == "generated" and r["variant"] == "original"]
    assert len(held) == len({r["family_id"] for r in held}) == 64
    cal = args.canonical / (args.model+"_pca_dev4")
    trace_file = cal / "calibration_trace.jsonl"
    cal_manifest = read(cal/"artifact_manifest.json")["files"]
    assert sha(trace_file) == cal_manifest["calibration_trace.jsonl"]["sha256"]
    trace = [r for r in readlines(trace_file) if r["task"] == task]
    assert len(trace) == 64 and not any(r["generation_performed"] for r in trace)
    generated = {}
    if not args.baseline:
        capture = args.runs/(args.model+"_calibration_"+args.task)
        generated = {(r["family_id"],r["variant"]):r for r in verified_rows(capture)}
        assert len(generated) == 64 and set(generated) == {(r["family_id"],r["variant"]) for r in trace}
    all_keys = [(r["family_id"],r["variant"]) for r in trace]
    matched = [key for key in all_keys if args.baseline or generated[key]["usable"]]
    spec=protocol["tasks"][task]
    canonical = load_asset(args.state/"frozen/plan/assets"/spec["basis_file"],expected_sha256=spec["basis_sha256"])
    common_mean = canonical.mean.astype(np.float64)
    args.output.mkdir(parents=True,exist_ok=True)
    retained = {}
    def fit(which):
        features=[]
        for row in trace:
            k=(row["family_id"],row["variant"])
            if k not in matched:
                continue
            if which == "generated":
                rec=generated[k]
                path=capture/rec["array"]
                assert sha(path) == rec["array_sha256"]
            else:
                path=cal/"calibration_states"/row["file"]
                assert sha(path)==row["sha256"]==cal_manifest["calibration_states/"+row["file"]]["sha256"]
            features.append(np.load(path,allow_pickle=False))
        mean,components,stats=fit_pca(np.concatenate(features),512)
        retained[which]=stats["cumulative_explained_variance"][511]
        path=args.output/(which+"_basis.npz")
        np.savez(path,mean=mean,components=components,layer=np.asarray(protocol["layer"],dtype=np.int32),schema=np.asarray(1,dtype=np.int32))
        return load_asset(path,expected_sha256=sha(path))
    if len(matched)<64:
        canonical = fit("canonical")
    else:
        retained["canonical"] = read(cal/(task+"_fit.json"))["cumulative_explained_variance"][511]
    assets={"canonical":canonical}
    if not args.baseline:
        assets["generated"]=fit("generated")
    codec=protocol["pca_codec"]
    records=[]
    with threadpool_limits(limits=args.threads):
        for r in sorted(held,key=lambda x:x["family_id"]):
            path=cases/r["array_file"]
            sealed(path)
            states=np.load(path,allow_pickle=False)
            assert sha(path)==r["array_file_sha256"]
            x=states.astype(np.float64)
            item={"family":r["family_id"],"token_rows":states.shape[0],"rank":512,"coefficient_codec":codec,
                  "wire_bits":r["packets"]["pca"]["wire_bits"],"common_den":float(((x-common_mean)**2).sum())}
            for label,a in assets.items():
                centered=x-a.mean.astype(np.float64)
                components=a.components.astype(np.float64)
                projection=(centered@components.T)@components+a.mean
                bits=encode_projected(states,a,dimensions=512,codec=codec)
                assert item["wire_bits"] == 8*len(bits)
                recon,_=reconstruct(bits,a,expected_dimensions=512,expected_codec=codec)
                item[label+"_den"]=float((centered**2).sum())
                item[label+"_projection"]=float(((projection-x)**2).sum())
                item[label+"_quantized"]=float(((recon.astype(np.float64)-x)**2).sum())
            records.append(item)
    sum_fields=["common_den"]+[label+"_"+metric for label in assets for metric in ("den","projection","quantized")]
    sums={k:sum(r[k] for r in records) for k in sum_fields}
    stats={}
    draws=np.random.default_rng(4756211).integers(0,64,(20000,64))
    d=np.array([r["common_den"] for r in records])
    for mode in ["projection","quantized"]:
        stats[mode]={}
        for label in assets:
            ss=sums[label+"_"+mode]
            stats[mode][label]={"rse_common_pct":100*ss/sums["common_den"],"rse_own_pct":100*ss/sums[label+"_den"]}
        if not args.baseline:
            delta=np.array([r["generated_"+mode]-r["canonical_"+mode] for r in records])
            stats[mode]["generated_minus_canonical_pp"]=100*delta.sum()/d.sum()
            stats[mode]["descriptive_95ci_pp"]=interval(100*delta[draws].sum(axis=1)/d[draws].sum(axis=1))
    # Replicate Table 5 at its published precision before any cross-basis interpretation.
    old={"qwen_qa":(13.594,21.434),"qwen_nav":(1.306,6.997),"llama_qa":(29.654,29.700),"llama_nav":(1.476,1.565)}
    if len(matched)==64:
        expected=old[args.model+"_"+args.task]
        for name, x in zip(["projection","quantized"],expected):
            assert abs(stats[name]["canonical"]["rse_common_pct"]-x)<0.00052
    write(args.output/"summary.json",{"model":args.model,"task":task,"baseline_only":args.baseline,"heldout_families":len(held),
                                      "usable_calibration_variants":len(matched),"independent_calibration_families":len({k[0] for k in matched}),
                                      "excluded_variants":[list(k) for k in all_keys if k not in matched],
                                      "exact_canonical":None if args.baseline else sum(r["exact_canonical"] for r in generated.values()),
                                      "rank":512,"coefficient_codec":codec,"retained_calibration_variance":retained,"pooled_rse":stats})
    table(args.output/"observations.csv",records)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["json","calibration"])
    for key in ["state","archive","output","canonical","runs"]:
        p.add_argument("--"+key,type=Path,required=key in ["state","archive","output"])
    p.add_argument("--baseline",action="store_true")
    p.add_argument("--model",choices=["qwen","llama"])
    p.add_argument("--task",choices=["qa","nav"])
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    sys.path[:0]=[str(args.state/"runtime/thesis_study"),str(args.state/"runtime/src")]
    if args.mode=="json":
        analyze_json(args)
    else:
        analyze_calibration(args)
