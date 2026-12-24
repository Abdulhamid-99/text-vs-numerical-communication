"""Independent standard-library check of the recorded QA answers, wire sizes and aggregates."""
import csv
from pathlib import Path
from hashlib import sha256
from math import comb
from statistics import mean
import json
import re
import struct

HERE=Path(__file__).resolve().parent
RUN=HERE/"qa_heldout"
FROZEN=HERE.parents[1]/"code/state_transfer/frozen/heldout"
LOW=108714


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def match(answer,expected):
    candidates=set(re.findall(r"(?<!\w)[A-Z]{16}(?!\w)",answer))
    return candidates=={expected}


def binomial_twosided(plus,minus):
    n=plus+minus
    if n==0:
        return 1.
    return min(1.,2*sum(comb(n,k) for k in range(1+min(plus,minus)))/2**n)


def clopper_pearson(x,n,alpha=.05):
    def invert(k,quantile):
        lo,hi=0.,1.
        for _ in range(72):
            p=(lo+hi)/2
            cdf=sum(comb(n,j)*p**j*(1-p)**(n-j) for j in range(k+1))
            if cdf>quantile: lo=p
            else: hi=p
        return (lo+hi)/2
    return [0. if x==0 else invert(x-1,1-alpha/2),
            1. if x==n else invert(x,alpha/2)]


def run():
    original=read(RUN/"summary.json")
    oracle_summary=read(RUN/"oracle_summary.json")
    families={f["family_id"]:f for f in read(FROZEN/"private_families.json")["families"] if f["task"]=="private_multidocument_qa_v1"}
    assert len(families)==64
    assert len(list((RUN/"sender").glob("*.json")))==128
    assert len(list((RUN/"receiver").glob("*.json")))==320
    assert len(list((RUN/"oracle_receiver").glob("*.json")))==64
    rows=[]
    for fid,f in sorted(families.items()):
        by_variant={}
        for variant in ["original","alternate"]:
            ep=f["episodes"][variant]
            st=ep["evaluator"]
            expected=dict(st["registry"])[dict(st["directory"])[st["queried_subject"]]]
            a=read(RUN/"sender"/f"{fid}_{variant}.json")
            assert a["source_exact"]==(a["message"]==ep["a_private_context"])
            empty=read(RUN/"receiver"/f"{fid}_none_empty.json")
            assert empty["sha"]==sha256(b"").hexdigest()
            row={"family_id":fid,"world":variant,"sender_exact":int(a["source_exact"]),"sender_eos":int(a["eos"]),
                 "empty_success":int(match(empty["answer"],expected))}
            for channel in ["text","latent"]:
                wire=(RUN/"sender"/f"{fid}_{variant}.{channel}").read_bytes()
                b=read(RUN/"receiver"/f"{fid}_{variant}_{channel}.json")
                assert a["sha"][channel]==b["sha"]==sha256(wire).hexdigest()
                assert len(wire)==a["packet_bytes"][channel]
                if channel=="latent":
                    magic,version,rows_n,dim=struct.unpack_from("<4sIII",wire)
                    assert magic==b"ILAT" and version==1 and rows_n==len(a["tokens"]) and dim==896
                    assert len(wire)==16+rows_n*dim*2 and any(wire[16:])
                else:
                    assert wire.decode("utf8")==a["message"]
                admitted=8*len(wire)<=LOW
                row.update({channel+"_bytes":len(wire),channel+"_admitted_low":int(admitted),
                    channel+"_high_success":int(match(b["answer"],expected)),channel+"_high_strict":int(b["answer"].strip()==expected),
                    channel+"_low_success":int(match(b["answer"] if admitted else empty["answer"],expected))})
            if variant=="original":
                o=read(RUN/"oracle_receiver"/f"{fid}.json")
                pkt=(RUN/"oracle_sender"/f"{fid}.text").read_bytes()
                assert o["sha"]==sha256(pkt).hexdigest() and pkt.decode("utf8")==ep["a_private_context"]
                row.update(oracle_text_success=int(match(o["answer"],expected)),oracle_text_strict=int(o["answer"].strip()==expected),
                           oracle_text_bytes=len(pkt),oracle_admitted_low=int(8*len(pkt)<=LOW))
            rows.append(row)
            by_variant[variant]=row.copy()
        original_row,alternate_row=by_variant.values()
        assert f["episodes"]["original"]["b_private_context"]==f["episodes"]["alternate"]["b_private_context"]
        assert f["episodes"]["original"]["query"]==f["episodes"]["alternate"]["query"]
        assert original_row["family_id"]==alternate_row["family_id"]
    first=[r for r in rows if r["world"]=="original"]
    assert len(first)==original["n_families"]==oracle_summary["n"]==64
    for ch in ["text","latent"]:
        fields=original["counts_original"][ch]
        for a,b in [("high","high_success"),("strict","high_strict"),("admitted_low","admitted_low"),("low","low_success")]:
            assert sum(r[ch+"_"+b] for r in first)==fields[a]
        assert fields["mean_bytes"]==mean(r[ch+"_bytes"] for r in first)
        assert fields["paired_follow_both_worlds_high"]==sum(rows[i][ch+"_high_success"]*rows[i+1][ch+"_high_success"] for i in range(0,len(rows),2))
    for condition in ["high","low"]:
        vals=[r["latent_"+condition+"_success"]-r["text_"+condition+"_success"] for r in first]
        plus,minus=vals.count(1),vals.count(-1)
        cmp=original[condition]
        assert cmp["latent_only"]==plus and cmp["text_only"]==minus and cmp["difference"]==mean(vals)
        assert abs(cmp["p"]-binomial_twosided(plus,minus))<1e-12
    assert oracle_summary["canonical_text_success"]==sum(r["oracle_text_success"] for r in first)
    assert oracle_summary["canonical_text_strict"]==sum(r["oracle_text_strict"] for r in first)
    assert oracle_summary["canonical_text_mean_bytes"]==mean(r["oracle_text_bytes"] for r in first)
    assert oracle_summary["canonical_text_admitted_low"]==sum(r["oracle_admitted_low"] for r in first)
    assert sum(r["sender_exact"] for r in first)==original["source_exact_original"]
    assert sum(1-r["sender_eos"] for r in first)==original["sender_hit_generation_limit_original"]
    for flag in [True,False]:
        group=[r for r in first if bool(r["sender_exact"])==flag]
        recommended=oracle_summary["by_source_quality"][str(flag)]
        assert len(group)==recommended["n"]
        for k,c in [("oracle_text","oracle_text_success"),("generated_text","text_high_success"),("generated_latent","latent_high_success")]:
            assert sum(r[c] for r in group)==recommended[k]
    intervals={"n":len(first),
        "method":"Per-rate exact binomial 95% intervals on independent original families. For the paired risk difference, jointly cover positive and negative discordance probabilities using separate 97.5% exact binomial intervals, then subtract their limits (conservative at least 95% coverage). Secondary descriptive intervals.",
        "individual":{},"paired_difference":{}}
    for field in ["text_high_success","latent_high_success","text_low_success","latent_low_success",
                  "empty_success","oracle_text_success"]:
        x=sum(r[field] for r in first)
        intervals["individual"][field]={"successes":x,"interval_95":clopper_pearson(x,len(first))}
    for budget in ["high","low"]:
        cmp=original[budget]
        positive=clopper_pearson(cmp["latent_only"],len(first),.025)
        negative=clopper_pearson(cmp["text_only"],len(first),.025)
        intervals["paired_difference"][budget]=[positive[0]-negative[1],positive[1]-negative[0]]
    (RUN/"intervals.json").write_text(json.dumps(intervals,indent=2),encoding="utf8")
    with (RUN/"episode_measurements.csv").open("w",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(first[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Verified 64 families, 128 BF16 state packets, 128 text packets, 320 receiver calls and 64 additional oracle cases.")


if __name__=="__main__":
    run()
