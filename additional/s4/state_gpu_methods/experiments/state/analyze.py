"""Score only complete GPU runs with the copied public grading and paired-analysis code."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parents[1]/"code/state_transfer"
sys.path.insert(0, str(RELEASE/"runtime/thesis_study"))
from analyze_study import task_response, task_scores
from paired_analysis import paired_binary


def read(path):
    return json.loads(path.read_bytes())


def score(model):
    incoming = HERE/"inputs_v1"/model
    out = HERE/"outputs_v1"/model
    binding = hashlib.sha256((incoming/"input.json").read_bytes()).hexdigest()
    inputs=read(incoming/"input.json")
    reference = read(out/"canary_ok.json")
    assert len(reference) == 2
    for witness in reference:
        assert hashlib.sha256((out/("canary_"+witness["family_id"]+".json")).read_bytes()).hexdigest() == witness["result_sha256"]
    script_digest = hashlib.sha256((HERE/"receiver.py").read_bytes()).hexdigest()
    for phase in ("canary","main"):
        run_status=read(out/(phase+"_status.json"))
        identity=read(out/(phase+"_identity.json"))
        assert run_status["input_sha256"]==identity["input_sha256"]==binding
        assert run_status["script_sha256"]==script_digest and run_status["status"]=="completed"
        assert identity["runtime"]["parameter_devices"]==["cuda:0"]
    assert read(out/"canary_identity.json")["runtime"] == read(out/"main_identity.json")["runtime"]
    status=read(out/"main_status.json")
    jobs=[r for r in inputs["items"] if r["source"]=="new" and r["arm"]!="canary"]
    assert status["status"]=="completed" and status["completed"]==len(jobs)==status["requested"]
    assert status["input_sha256"]==binding
    worlds={f["family_id"]:f for f in read(RELEASE/"frozen/heldout/private_families.json")["families"]}
    with ZipFile(RELEASE.parent/"state_replay/observations.zip") as archive:
        records=[json.loads(x) for x in archive.read("graded_actual.jsonl").splitlines()]
    archived={(r["condition"],r["family_id"]):r for r in records if r["model"]==model}
    graded={}
    per_family=[]
    for row in inputs["items"]:
        arm=row["arm"]
        if arm=="canary":
            continue
        fid=row["family_id"]
        condition="no_comm" if not row["rank"] else "pca_generated"
        orig=archived[condition,fid]
        if row["source"]=="new":
            new=read(out/(arm+"_"+fid+".json"))
            assert new["packet_sha256"]==row["packet_sha256"]
            assert new["input_sha256"]==binding and new["result"]["status"]=="completed"
            assert new["rank"]==row["rank"] and new["result"]["output_ids"]
            adapted=task_response(worlds[fid],new["result"])
            success=task_scores(worlds[fid],adapted)["original"]["success"]
        else:
            assert orig["execution_status"]=="completed"
            assert row["source"]=="recorded_no_message" or row["packet_sha256"]==row["original_packet_sha256"]
            success=orig["score_original"]["success"]
        graded[arm,fid]=success
        if arm!="matched":
            continue
        # Only one input row per model/family per arm; order does not determine scoring.
    for r in inputs["items"]:
        if r["arm"]!="adaptive":
            continue
        fid=r["family_id"]
        original=archived["pca_generated",fid]
        none=archived["no_comm",fid]["score_original"]["success"]
        text=archived["text_generated",fid]
        matched=next(x for x in jobs if x["arm"]=="matched" and x["family_id"]==fid)
        frozen=inputs["settings"]["pca_codec"]
        line=dict(model=model,task=r["task"],family_id=fid,stratum=original["stratum"],cap=r["cap"],
            adaptive_rank=r["rank"],adaptive_bits=r["wire_bits"],adaptive_bytes=r["wire_bits"]//8,
            adaptive_packet_sha256=r["packet_sha256"],adaptive_success=graded["adaptive",fid],
            adaptive_source=r["source"],no_message=none,text_bits=text["wire_bits"],text_bytes=text["wire_bits"]//8,
            text_success=text["score_original"]["success"])
        for precision in ("int4","int8"):
            bits=original["wire_bits"] if precision==frozen else matched["wire_bits"]
            high=original["score_original"]["success"] if precision==frozen else graded["matched",fid]
            line.update({precision+"_bits":bits,precision+"_bytes":bits//8,
                         precision+"_packet_sha256":r["original_packet_sha256"] if precision==frozen else matched["packet_sha256"],
                         precision+"_high":bool(high),
                         precision+"_admitted":bits<=r["cap"],precision+"_low":bool(high if bits<=r["cap"] else none)})
        assert text["wire_bits"]<=r["cap"]
        per_family.append(line)
    assert len(per_family)==len(set(r["family_id"] for r in per_family))==128
    summaries=[]
    comparisons=[]
    for task in sorted(inputs["settings"]["tasks"]):
        subset=[r for r in per_family if r["task"]==task]
        assert len(subset)==64
        ids=[r["family_id"] for r in subset]
        strata={r["family_id"]:r["stratum"] for r in subset}
        frozen=inputs["settings"]["pca_codec"]
        summary=dict(model=model,task=task,fixed_precision=frozen,
                     adaptive_ranks=dict(Counter(r["adaptive_rank"] for r in subset)),
                     adaptive_mean_bits=mean(r["adaptive_bits"] for r in subset),
                     text_mean_bits=mean(r["text_bits"] for r in subset),
                     adaptive_success=sum(r["adaptive_success"] for r in subset),
                     text_success=sum(r["text_success"] for r in subset),
                     adaptive_admitted=sum(r["adaptive_rank"]>0 for r in subset),
                     changed_adaptive_calls=sum(r["adaptive_source"]=="new" for r in subset))
        for p in ("int4","int8"):
            summary[p]={suffix:sum(r[p+"_"+suffix] for r in subset) for suffix in ("high","low","admitted")}
            summary[p]["mean_offered_bits"]=mean(r[p+"_bits"] for r in subset)
            summary[p]["mean_sent_low_bits"]=mean(r[p+"_bits"]*r[p+"_admitted"] for r in subset)
        contrasts=[("int8_high","int4_high"),("int8_low","int4_low"),
                   ("adaptive_success",frozen+"_low"),("adaptive_success","text_success"),
                   ("int4_high","text_success"),("int8_high","text_success"),
                   ("int4_low","text_success"),("int8_low","text_success")]
        for left,right in contrasts:
            rates=[{r["family_id"]:bool(r[k]) for r in subset} for k in (left,right)]
            result=paired_binary(*rates,expected_family_ids=ids,strata=strata)
            comparisons.append({"model":model,"task":task,"left":left,"right":right,**result})
        summaries.append(summary)
    (out/"summary.json").write_text(json.dumps(summaries,indent=2),encoding="utf-8")
    (out/"paired_contrasts.json").write_text(json.dumps(comparisons,indent=2),encoding="utf-8")
    with (out/"paired_families.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=per_family[0])
        writer.writeheader(); writer.writerows(per_family)
    print(json.dumps(summaries,indent=2))


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("models",nargs="+",choices=["qwen","llama"])
    for label in args.parse_args().models:
        score(label)
