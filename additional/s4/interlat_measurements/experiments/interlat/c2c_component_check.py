"""Check the released C2C projector with real caches without sharing either party's private view."""
from pathlib import Path
import json
import sys
import hashlib

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"upstream_c2c"))
from rosetta.model.projector import load_projector

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def load_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def cache(folder, content):
    model=AutoModelForCausalLM.from_pretrained(HERE/folder,local_files_only=True,torch_dtype=torch.float32).eval()
    tok=AutoTokenizer.from_pretrained(HERE/folder,local_files_only=True)
    with torch.inference_mode():
        caches=[model(**tok(s,return_tensors="pt"),use_cache=True).past_key_values for s in content]
    return caches


if __name__=="__main__":
    root=HERE.parents[1]/"code/state_transfer/frozen/heldout"
    sender=next(r for r in load_json(root/"A/input.json")["items"] if r["id"]=="heldout_qa_00000_original")["view"]
    receiver=next(r for r in load_json(root/"private_B_views.json")["items"] if r["family_id"]=="heldout_qa_00000")["view"]
    prompt_a=sender["public_instruction"]+"\n"+sender["private_context"]
    prompt_b=receiver["public_instruction"]+"\n"+receiver["private_context"]+"\n"+receiver["query"]
    c_a=cache("sender_base",[prompt_a])[0]
    c_b=cache("receiver_base",[prompt_b])[0]
    c2c_dir=HERE/"c2c_smoke"
    cfg=load_json(c2c_dir/"projector_config.json")
    assert cfg["0"]["1"]["0"]==[[0,0]]
    assert torch.equal(torch.tensor([int(x) for x in cfg["0"]["1"]]),torch.arange(len(cfg["0"]["1"])))
    pts=c2c_dir/"projector_0.pt"
    with pts.open("rb") as f:
        sha=hashlib.file_digest(f,"sha256").hexdigest()
    tree=load_json(HERE/"c2c_fuser_tree.json")
    assert sha==next(x["lfs"]["oid"] for x in tree if x["path"].endswith("/projector_0.pt"))
    projector=load_projector(str(c2c_dir/"projector_0.json")).float().eval()
    projector.load_state_dict(torch.load(pts,map_location="cpu",weights_only=True),strict=True)
    ka,va=c_a[0]
    kb,vb=c_b[0]
    assert ka.shape[-2]!=kb.shape[-2]
    with torch.inference_mode():
        try:
            projector((ka,va),(kb,vb))
        except RuntimeError as e:
            err=str(e)
        else:
            raise AssertionError("Native unequal views unexpectedly passed the trained fuser.")
        # A single, equally long final slice on both sides tests the numerical operation only.
        # Taking these positions does not establish a meaningful cross-prompt token alignment.
        out=projector((ka[:,:,-1:,:],va[:,:,-1:,:]),(kb[:,:,-1:,:],vb[:,:,-1:,:]))
    assert all(x.isfinite().all() for x in out)
    d=[float((v-target[:,:,-1:,:]).abs().max()) for v,target in zip(out,(kb,vb))]
    assert max(d)>0
    result={"purpose":"CPU interoperability preflight on one original QA episode, no task accuracy or latency measurement.",
        "fuser_revision":load_json(HERE/"c2c_hub.json")["sha"],"projector_sha256":sha,
        "sender_model":"Qwen2.5-0.5B-Instruct","receiver_model":"Qwen3-0.6B",
        "source_K_shape":list(ka.shape),"target_K_shape":list(kb.shape),
        "shared_position_fuser_output_shapes":[list(x.shape) for x in out],
        "max_absolute_KV_change":d,"unaligned_private_view_result":err,
        "full_sender_cache_bytes_at_BF16_before_metadata":sum((k.numel()+v.numel())*2 for k,v in c_a),
        "limitations":"An operational private-view baseline must define an aligned span or a different explicit transport contract. The official demo uses aligned/shared prompt tokens. The one-position operation is not end-to-end C2C, and the dense byte count is specific to sending this entire uncompressed source cache."}
    (c2c_dir/"result.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result,indent=2))
