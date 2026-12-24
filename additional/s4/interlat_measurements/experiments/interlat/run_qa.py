"""Paired QA test of a public Interlat-style actor, its text control and an empty channel."""
from pathlib import Path
from argparse import ArgumentParser
import hashlib
import json
import struct
import sys
import time
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
STATE = HERE.parents[1] / "code/state_transfer"
RUNTIME = STATE / "runtime"
sys.path[:0] = [str(RUNTIME / "thesis_study"), str(RUNTIME / "src"), str(HERE / "upstream/core_training")]
from task_prompts import sender_messages, receiver_parts
from private_tasks import score_answer
from hidden_model import ModelWithInsertedHiddenState

FROZEN = STATE / "frozen/heldout"
OUT = HERE / "qa_heldout"
HEADER = struct.Struct("<4sIII")
WIDTH = 896
LOW = 108714
TASK = "private_multidocument_qa_v1"
torch.set_num_threads(3)
torch.set_num_interop_threads(1)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def load_llm(folder, device):
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(folder, torch_dtype=dtype, local_files_only=True,
                                                  attn_implementation="sdpa").to(device).eval()
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, padding_side="left")
    return model, tok


def groups(rows, count):
    for start in range(0, len(rows), count):
        yield rows[start:start + count]


def encode_states(row):
    data = row.to(torch.bfloat16).cpu().contiguous()
    assert data.ndim == 2 and data.shape[1] == WIDTH and sys.byteorder == "little"
    return HEADER.pack(b"ILAT", 1, data.shape[0], WIDTH) + data.view(torch.uint16).numpy().tobytes()


def decode_states(wire):
    magic, version, length, width = HEADER.unpack_from(wire)
    if (magic, version, width) != (b"ILAT", 1, WIDTH) or len(wire) != HEADER.size + 2 * length * width or length < 1:
        raise ValueError("Malformed BF16 state packet")
    return torch.frombuffer(bytearray(wire[HEADER.size:]), dtype=torch.bfloat16).reshape(length, width)


def sender(args):
    items = [x for x in read(FROZEN / "A/input.json")["items"] if x["task"] == TASK]
    fids = sorted({x["family_id"] for x in items})[:args.families]
    items = sorted((x for x in items if x["family_id"] in fids), key=lambda x: (x["family_id"],x["variant"]))
    out = OUT / "sender"
    out.mkdir(parents=True, exist_ok=True)
    items = [x for x in items if not (out / (x["id"] + ".json")).exists()]
    model, tok = load_llm(HERE / "sender_base", args.device)
    for batch in groups(items,args.batch):
        prompts = [tok.apply_chat_template(sender_messages(x["view"]),tokenize=False,add_generation_prompt=True) for x in batch]
        enc = tok(prompts,padding=True,return_tensors="pt",add_special_tokens=False).to(args.device)
        with torch.inference_mode():
            result = model.generate(**enc,max_new_tokens=64,do_sample=False,return_dict_in_generate=True,
                                    output_hidden_states=True,pad_token_id=tok.pad_token_id)
        generated = result.sequences[:,enc.input_ids.shape[1]:]
        stops = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id,list)
                    else [model.generation_config.eos_token_id])
        for i,x in enumerate(batch):
            ids = generated[i].tolist()
            cut = next((j + 1 for j,v in enumerate(ids) if v in stops),len(ids))
            ids = ids[:cut]
            message = tok.decode(ids,skip_special_tokens=True)
            states = torch.stack([s[-1][i,-1] for s in result.hidden_states[:cut]])
            wire = encode_states(states)
            assert torch.equal(decode_states(wire),states.to(dtype=torch.bfloat16,device="cpu"))
            packets = {"text":message.encode("utf8"),"latent":wire}
            for channel, payload in packets.items():
                (out / (x["id"] + "." + channel)).write_bytes(payload)
            record = {"id":x["id"],"family":x["family_id"],"variant":x["variant"],
                      "source_exact":message==x["view"]["private_context"],"tokens":ids,"message":message,
                      "eos":ids[-1] in stops,"device":args.device,
                      "packet_bytes":{k:len(v) for k,v in packets.items()},"sha":{k:digest(v) for k,v in packets.items()}}
            write_json(out / (x["id"]+".json"),record)
        print("A",batch[-1]["id"],flush=True)


def text_embedding(tok, model, s, device):
    ids = tok.encode(s,add_special_tokens=False)
    idx = torch.tensor(ids,dtype=torch.long,device=device)
    return model.get_input_embeddings()(idx)


def receiver(args):
    items = sorted((x for x in read(FROZEN / "private_B_views.json")["items"] if x["task"]==TASK),
                   key=lambda x:x["family_id"])[:args.families]
    out, source = OUT/"receiver", OUT/"sender"
    out.mkdir(parents=True,exist_ok=True)
    base,tok=load_llm(HERE / "candidate_export",args.device)
    client=SimpleNamespace(tokenizer=tok,model=base)
    cfg=read(HERE/"candidate_export/prepended_config.json")
    model=ModelWithInsertedHiddenState(base,cfg["prepended_length"],cfg["hidden_size"],
                                      num_heads=cfg["mha_num_heads"]).to(args.device,dtype=base.dtype).eval()
    weights=torch.load(HERE/"candidate_export/hidden_mha_state.pt",map_location="cpu",weights_only=True)
    for key in ["hidden_mha","post_ln","pre_ln","adaptive_proj"]:
        getattr(model,key).load_state_dict(weights[key],strict=True)
    assert tok.encode("<bop>",add_special_tokens=False)==[151666] and tok.encode("<eop>",add_special_tokens=False)==[151667]
    cases = []
    for x in items:
        for variant,channel in [("original","text"),("alternate","text"),("original","latent"),("alternate","latent"),("none","empty")]:
            fid=x["family_id"]
            output=out/f"{fid}_{variant}_{channel}.json"
            if not output.exists(): cases.append((x["view"],fid,variant,channel,output))
    for rows in groups(cases,args.batch):
        embeddings, hashes = [], []
        with torch.inference_mode():
            for view,fid,variant,channel,_ in rows:
                tag=f"{fid}_{variant}"
                wire=b"" if channel=="empty" else (source/f"{tag}.{channel}").read_bytes()
                # B receives the packet only. It never reads A's source trace.
                hashes.append(digest(wire))
                if channel=="latent":
                    h=decode_states(wire).to(args.device,base.dtype).unsqueeze(0)
                    content=model.process_hidden_states(h).squeeze(0)
                else:
                    content=text_embedding(tok,base,wire.decode("utf8"),args.device)
                _,parts=receiver_parts(client,view)
                before=text_embedding(tok,base,parts["prefix_text"]+"<bop>",args.device)
                after=text_embedding(tok,base,"<eop>"+parts["suffix_text"],args.device)
                embeddings.append(torch.cat([before,content,after],dim=0))
            longest=max(x.shape[0] for x in embeddings)
            batch=embeddings[0].new_zeros(len(rows),longest,WIDTH)
            mask=torch.zeros((len(rows),longest),dtype=torch.long,device=args.device)
            for i,x in enumerate(embeddings):
                batch[i,-len(x):]=x
                mask[i,-len(x):]=1
            generated=base.generate(inputs_embeds=batch,attention_mask=mask,max_new_tokens=32,do_sample=False,
                                    pad_token_id=tok.pad_token_id)
        for i,(_,fid,variant,channel,output) in enumerate(rows):
            write_json(output,{"family":fid,"variant":variant,"channel":channel,"sha":hashes[i],"device":args.device,
                               "answer":tok.decode(generated[i],skip_special_tokens=True)})
        print("B",rows[-1][4].stem,flush=True)


def analyze(args):
    from scipy.stats import binomtest
    import numpy as np
    families=sorted((x for x in read(FROZEN/"private_families.json")["families"] if x["task"]==TASK),
                    key=lambda x:x["family_id"])[:args.families]
    rows=[]
    for f in families:
        fid=f["family_id"]
        empty=read(OUT/"receiver"/f"{fid}_none_empty.json")
        assert empty["sha"]==digest(b"")
        for variant in ("original","alternate"):
            ep=f["episodes"][variant]
            a=read(OUT/"sender"/f"{fid}_{variant}.json")
            row={"family":fid,"variant":variant,"source_exact":a["source_exact"],"sender_eos":a["eos"]}
            for ch in ("text","latent","empty"):
                payload=(OUT/"sender"/f"{fid}_{variant}.{ch}").read_bytes() if ch!="empty" else b""
                pred=read(OUT/"receiver"/f"{fid}_{variant}_{ch}.json") if ch!="empty" else empty
                assert pred["sha"]==digest(payload)
                if ch!="empty":
                    assert a["sha"][ch]==digest(payload) and a["packet_bytes"][ch]==len(payload)
                score=score_answer(ep,pred["answer"])
                row[ch]={"bytes":len(payload),"high":bool(score["success"]),"strict":bool(score["strict_success"]),
                         "status":score["status"],"admitted_low":8*len(payload)<=LOW,
                         "low":bool(score_answer(ep,pred["answer"] if 8*len(payload)<=LOW else empty["answer"])["success"])}
            rows.append(row)
    orig=[r for r in rows if r["variant"]=="original"]
    summary={"n_families":len(orig),"counts_original":{},
             "paired_original_comparison":"latent minus text, exploratory matched original episodes, two-sided exact McNemar",
             "source_exact_original":sum(x["source_exact"] for x in orig),
             "sender_hit_generation_limit_original":sum(not x["sender_eos"] for x in orig)}
    for ch in ("text","latent","empty"):
        summary["counts_original"][ch]={k:sum(r[ch][k] for r in orig) for k in ("high","strict","admitted_low","low")}
        summary["counts_original"][ch]["mean_bytes"]=float(np.mean([r[ch]["bytes"] for r in orig]))
        summary["counts_original"][ch]["paired_follow_both_worlds_high"]=sum(rows[i][ch]["high"] and rows[i+1][ch]["high"] for i in range(0,len(rows),2))
    for budget in ("high","low"):
        ds=np.array([int(r["latent"][budget])-int(r["text"][budget]) for r in orig])
        plus,minus=int((ds>0).sum()),int((ds<0).sum())
        summary[budget]={"latent_only":plus,"text_only":minus,"difference":float(ds.mean()),
                         "p":float(binomtest(plus,plus+minus).pvalue) if plus+minus else 1.0}
    write_json(OUT/"scores.json",rows)
    write_json(OUT/"summary.json",summary)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("stage",choices=["sender","receiver","analyze"])
    parser.add_argument("--families",type=int,default=64)
    parser.add_argument("--batch",type=int,default=4)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=parser.parse_args()
    if not 1<=args.families<=64 or args.batch<1: parser.error("Invalid family or batch count")
    {"sender":sender,"receiver":receiver,"analyze":analyze}[args.stage](args)
