"""Exploratory held-out PCA reconstruction versus calibration token coverage.

Token identity here refers to a token at an encoded sender-message position.
The evaluation analysis sees token IDs only after model outcomes were recorded.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from analyze import read, readlines, sha, table, write


def main(a):
    sys.path.insert(0,str(a.state/"runtime/src"))
    from budgetfair.comm.pca_packet import load_asset, reconstruct
    spec=read(a.state/"frozen/plan/protocol.json")["models"]
    manifest=read(a.archive/"artifact_manifest.json")["files"]
    output=[]
    summary={}
    for model,config in spec.items():
        cal=a.canonical/(model+"_pca_dev4")
        tracer=cal/"calibration_trace.jsonl"
        assert sha(tracer)==read(cal/"artifact_manifest.json")["files"][tracer.name]["sha256"]
        trace=readlines(tracer)
        s=a.archive/(model+"_sender")/"runtime/stage"
        source=s/"encodings.jsonl"
        assert sha(source)==manifest[source.relative_to(a.archive).as_posix()]["sha256"]
        holds=[r for r in readlines(source) if r["variant"]=="original" and r["kind"]=="generated"]
        summary[model]={}
        for task, asset in config["tasks"].items():
            enc=load_asset(a.state/"frozen/plan/assets"/asset["basis_file"],expected_sha256=asset["basis_sha256"])
            V=set(t for r in trace if r["task"]==task for t in r["encoding"]["message_token_ids"])
            seen_test=set()
            cells=[r for r in holds if r["task"]==task]
            assert len(cells)==len({r["family_id"] for r in cells})==64
            sums=defaultdict(lambda:np.zeros(3,dtype=np.float64))
            for r in cells:
                array=s/r["array_file"]
                packet=s/r["packets"]["pca"]["file"]
                assert sha(array)==r["array_file_sha256"]==manifest[array.relative_to(a.archive).as_posix()]["sha256"]
                assert sha(packet)==r["packets"]["pca"]["sha256"]==manifest[packet.relative_to(a.archive).as_posix()]["sha256"]
                x=np.load(array,allow_pickle=False).astype(np.float64)
                ids=r["encoding"]["message_token_ids"]
                assert x.shape[0]==len(ids)
                seen_test.update(ids)
                recon,_=reconstruct(packet.read_bytes(),enc,expected_dimensions=512,expected_codec=config["pca_codec"])
                den=np.square(x-enc.mean).sum(axis=1)
                err=np.square(x-recon.astype(np.float64)).sum(axis=1)
                unseen=np.array([t not in V for t in ids])
                for name,mask in [("seen",~unseen),("unseen",unseen)]:
                    line=np.array([int(mask.sum()),err[mask].sum(),den[mask].sum()])
                    sums[name]+=line
                    output.append({"model":model,"task":task,"family":r["family_id"],"coverage":name,
                                   "n":int(line[0]),"error_squared_sum":line[1],"den_squared_sum":line[2]})
            n,err,den=sums["seen"]+sums["unseen"]
            summary[model][task]={"calibration_types":len(V),"heldout_types":len(seen_test),
                "unseen_token_types":len(seen_test-V),"test_positions":int(n),
                "unseen_positions":int(sums["unseen"][0]),"unseen_position_pct":100*sums["unseen"][0]/n,
                "pooled_quantized_rse_pct":100*err/den,"rse_pct_by_coverage":{k:100*v[1]/v[2] for k,v in sums.items() if v[2]>0},
                "unseen_fraction_of_error":sums["unseen"][1]/err}
    write(a.output/"summary.json",summary)
    table(a.output/"family_coverage.csv",output)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("state","archive","canonical","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    with threadpool_limits(limits=3):
        main(a)
