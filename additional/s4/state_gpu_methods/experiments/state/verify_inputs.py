"""Validate released B-only packet inputs against the public frozen data on CPU."""
import hashlib
import json
from pathlib import Path
from collections import Counter
import sys

HERE=Path(__file__).resolve().parent
RELEASE=HERE.parents[1]/"code/state_transfer"
sys.path.insert(0,str(RELEASE/"runtime/src"))
from budgetfair.comm.pca_packet import FRAME, load_asset, reconstruct
from budgetfair.comm.tensor_packet import decode_packet


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def main():
    protocol=(RELEASE/"frozen/plan/protocol.json").read_bytes()
    plan=json.loads(protocol)
    views={v["family_id"]:v for v in json.loads((RELEASE/"frozen/heldout/private_B_views.json").read_bytes())["items"]}
    for model in ("qwen","llama"):
        incoming=HERE/"inputs_v1"/model
        inputs=json.loads((incoming/"input.json").read_bytes())
        assert inputs["plan_sha256"]==sha(protocol) and inputs["settings"]==plan["models"][model]
        settings=inputs["settings"]
        assets={task:load_asset(RELEASE/"frozen/plan/assets"/r["basis_file"],expected_sha256=r["basis_sha256"])
                for task,r in settings["tasks"].items()}
        count=Counter()
        cases=set()
        paths=set()
        for r in inputs["items"]:
            item=(r["arm"],r["family_id"])
            assert item not in cases
            cases.add(item)
            assert views[r["family_id"]]["view"]==r["view"] and views[r["family_id"]]["task"]==r["task"]
            assert r["model"]==model and r["rank"]>0
            assert r["cap"]==settings["tasks"][r["task"]]["low_budget_bits"]
            pp=Path(r["file"])
            assert pp.parent==Path("packets") and pp.name==r["arm"]+"_"+r["family_id"]+".bin"
            paths.add(pp.as_posix())
            packet=(incoming/pp).read_bytes()
            assert sha(packet)==r["packet_sha256"] and len(packet)*8==r["wire_bits"]
            inner=decode_packet(packet[FRAME.size:])
            assert inner.array.shape==(r["rows"],r["rank"]) and inner.codec==r["precision"]
            assert packet[:4]==b"PCA1" and packet[4:36].hex()==assets[r["task"]].fingerprint
            if r["arm"]=="adaptive":
                assert len(packet)*8<=r["cap"] and r["precision"]==settings["pca_codec"]
                width=max(0,(r["cap"]//8-64)//r["rows"]-4)*(2 if r["precision"]=="int4" else 1)
                assert r["rank"]==min(512,width)
                assert (r["source"]=="recorded_pca")== (r["packet_sha256"]==r["original_packet_sha256"])
            elif r["arm"]=="matched":
                assert r["source"]=="new" and r["rank"]==512 and r["precision"]!=settings["pca_codec"]
            else:
                assert r["arm"]=="canary" and r["source"]=="new" and r["packet_sha256"]==r["original_packet_sha256"]
            count[r["arm"],r["source"]]+=1
        assert paths=={x.relative_to(incoming).as_posix() for x in (incoming/"packets").glob("*.bin")}
        assert count[("matched","new")]==128 and count[("canary","new")]==2
        assert count[("adaptive","new")]+count[("adaptive","recorded_pca")]==128
        print(model,dict(count))


if __name__=="__main__":
    main()
