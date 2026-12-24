"""Canonical private directory over text, using the identical trained actor and QA prompt."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import run_qa as q


def prepare():
    records=[r for r in q.read(q.FROZEN/"A/input.json")["items"] if r["task"]==q.TASK and r["variant"]=="original"]
    assert len(records)==64
    out=q.OUT/"oracle_sender"
    out.mkdir(parents=True,exist_ok=True)
    for r in records:
        (out/(r["family_id"]+".text")).write_bytes(r["view"]["private_context"].encode("utf8"))


def infer():
    items=sorted((r for r in q.read(q.FROZEN/"private_B_views.json")["items"] if r["task"]==q.TASK),key=lambda r:r["family_id"])
    assert len(items)==64
    out=q.OUT/"oracle_receiver"
    out.mkdir(parents=True,exist_ok=True)
    remaining=[r for r in items if not (out/(r["family_id"]+".json")).exists()]
    base,tok=q.load_llm(q.HERE/"candidate_export","cpu")
    shared=SimpleNamespace(model=base,tokenizer=tok)
    with torch.inference_mode():
        for batch in q.groups(remaining,4):
            tensors, hashes=[],[]
            for r in batch:
                packet=(q.OUT/"oracle_sender"/(r["family_id"]+".text")).read_bytes()
                hashes.append(q.digest(packet))
                _,parts=q.receiver_parts(shared,r["view"])
                tensors.append(torch.cat([q.text_embedding(tok,base,s,"cpu") for s in
                      (parts["prefix_text"]+"<bop>",packet.decode("utf8"),"<eop>"+parts["suffix_text"])]))
            ln=max(map(len,tensors))
            x=tensors[0].new_zeros(len(tensors),ln,q.WIDTH)
            mask=torch.zeros(len(tensors),ln,dtype=torch.long)
            for i,t in enumerate(tensors):
                x[i,-len(t):]=t
                mask[i,-len(t):]=1
            ids=base.generate(inputs_embeds=x,attention_mask=mask,max_new_tokens=32,do_sample=False,pad_token_id=tok.pad_token_id)
            for i,r in enumerate(batch):
                q.write_json(out/(r["family_id"]+".json"),{"family":r["family_id"],"sha":hashes[i],"answer":tok.decode(ids[i],skip_special_tokens=True)})
            print("Oracle",r["family_id"],flush=True)


def evaluate():
    raws=sorted((r for r in q.read(q.FROZEN/"private_families.json")["families"] if r["task"]==q.TASK),key=lambda r:r["family_id"])
    assert len(raws)==64
    by_family={r["family"]:r for r in q.read(q.OUT/"scores.json") if r["variant"]=="original"}
    rows=[]
    for f in raws:
        fid=f["family_id"]
        ep=f["episodes"]["original"]
        wire=(q.OUT/"oracle_sender"/(fid+".text")).read_bytes()
        assert wire==ep["a_private_context"].encode("utf8")
        result=q.read(q.OUT/"oracle_receiver"/(fid+".json"))
        assert result["sha"]==q.digest(wire)
        sc=q.score_answer(ep,result["answer"])
        rows.append({"family":fid,"oracle_exact":bool(sc["success"]),"strict":bool(sc["strict_success"]),
                     "bytes":len(wire),"source_copy_exact":by_family[fid]["source_exact"]})
    summary={"n":len(rows),"canonical_text_success":sum(r["oracle_exact"] for r in rows),
             "canonical_text_strict":sum(r["strict"] for r in rows),"canonical_text_mean_bytes":sum(r["bytes"] for r in rows)/len(rows),
             "canonical_text_admitted_low":sum(8*r["bytes"]<=q.LOW for r in rows),"by_source_quality":{}}
    for flag in [True,False]:
        group=[r for r in rows if r["source_copy_exact"]==flag]
        summary["by_source_quality"][str(flag)]={"n":len(group),"oracle_text":sum(r["oracle_exact"] for r in group),
            "generated_text":sum(by_family[r["family"]]["text"]["high"] for r in group),
            "generated_latent":sum(by_family[r["family"]]["latent"]["high"] for r in group)}
    q.write_json(q.OUT/"oracle_scores.json",rows)
    q.write_json(q.OUT/"oracle_summary.json",summary)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=["prepare","infer","evaluate"])
    a=ap.parse_args()
    torch.set_num_threads(2)
    {"prepare":prepare,"infer":infer,"evaluate":evaluate}[a.stage]()
