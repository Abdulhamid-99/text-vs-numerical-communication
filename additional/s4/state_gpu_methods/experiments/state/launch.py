"""Run GPU stages serially; the scorer and historical continuations stay on host."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parents[1] / "code/state_transfer"


def run(model, cache, revision, canary_only=False):
    with ZipFile(RELEASE.parent / "state_replay/observations.zip") as archive:
        archived = [json.loads(line) for line in archive.read("graded_actual.jsonl").splitlines()]
    expected = {r["family_id"]: r for r in archived if r["condition"] == "pca_generated" and r["model"] == model}
    out = HERE / "outputs_v1" / model
    out.mkdir(parents=True, exist_ok=True)
    pins = json.loads((RELEASE/"frozen/plan/protocol.json").read_bytes())
    binding = {"image": revision, "published_image": pins["image_id"],
               "input": hashlib.sha256((HERE/"inputs_v1"/model/"input.json").read_bytes()).hexdigest(),
               "worker": hashlib.sha256((HERE/"receiver.py").read_bytes()).hexdigest()}
    for phase in ("canary","main"):
        receipt = out/(phase+"_status.json")
        if receipt.exists():
            saved = json.loads(receipt.read_bytes())
            assert (saved["input_sha256"],saved["script_sha256"]) == (binding["input"],binding["worker"])
    lock = out/"execution_binding.json"
    if lock.exists():
        assert json.loads(lock.read_bytes()) == binding
    else:
        lock.write_text(json.dumps(binding,indent=2),encoding="utf-8")
    cmd = ["docker","run","--rm","--pull=never","--network","none","--gpus","device=0",
           "--name","round1-state-"+model,"--read-only","--cap-drop","ALL","--security-opt","no-new-privileges:true",
           "--tmpfs","/tmp:rw,size=2g","--shm-size","1g"]
    for path, inside, mode in [
        (RELEASE/"runtime","/code","ro"), (RELEASE/"frozen/plan/assets","/assets","ro"),
        (HERE/"receiver.py","/worker.py","ro"), (HERE/"inputs_v1"/model,"/input","ro"),
        (cache,"/modelhub","ro"),(out,"/out","rw")]:
        cmd += ["--mount",f"type=bind,source={path},target={inside}" + (",readonly" if mode=="ro" else "")]
    for entry in ["HF_HUB_CACHE=/modelhub","HF_HOME=/tmp/hf","HF_HUB_OFFLINE=1","TRANSFORMERS_OFFLINE=1",
                  "PYTHONDONTWRITEBYTECODE=1","PYTHONPATH=/code/src:/code/thesis_study",
                  "OMP_NUM_THREADS=4","MKL_NUM_THREADS=4","OPENBLAS_NUM_THREADS=4"]:
        cmd += ["-e",entry]
    cmd += ["--entrypoint","python",revision,"-B","-u","/worker.py"]
    for phase in (("canary",) if canary_only else ("canary","main")):
        if phase=="canary" and (out/"canary_ok.json").is_file():
            print(model,"verifying retained canaries", flush=True)
        else:
            with (out/(phase+"_process.log")).open("ab") as log:
                subprocess.run(cmd + [phase], stdout=log, stderr=subprocess.STDOUT,check=True)
        status=json.loads((out/(phase+"_status.json")).read_bytes())
        assert status["status"]=="completed" and status["completed"]==status["requested"]
        assert (status["input_sha256"],status["script_sha256"]) == (binding["input"],binding["worker"])
        if phase=="canary":
            assert status["completed"]==2
            checked = []
            for path in sorted(out.glob("canary_heldout_*.json")):
                new=json.loads(path.read_bytes())
                original=expected[new["family_id"]]
                result=new["result"]
                assert (result["output_ids"],result["answer"],result["wire_bits"]) == (
                    original["output_ids"],original["answer"],original["wire_bits"]), new["family_id"]
                checked.append({"family_id":new["family_id"],"output_tokens":len(result["output_ids"]),
                                "result_sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
            assert len(checked)==2
            (out/"canary_ok.json").write_text(json.dumps(checked,indent=2),encoding="utf-8")
        print(model,phase,status,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--model",choices=["qwen","llama","both"],default="both")
    p.add_argument("--image",default="thesis-study:runtime-v2",
                   help="Local historical or rebuilt public state-transfer image to resolve by immutable digest")
    p.add_argument("--canary-only",action="store_true")
    a=p.parse_args()
    image=subprocess.check_output(["docker","image","inspect",a.image,"--format","{{.Id}}"],text=True).strip()
    for label in (["qwen","llama"] if a.model=="both" else [a.model]):
        run(label,a.cache.resolve(),image,a.canary_only)
