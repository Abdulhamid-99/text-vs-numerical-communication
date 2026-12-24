"""Schedule isolated calibration and JSON grammar jobs one at a time."""
import argparse
import json
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
CAL = HERE.parent / "calibration_json"
RELEASE = HERE.parents[1] / "code/state_transfer"


def run_one(model, kind, cache, image):
    key = model + "_" + kind
    output = CAL / "outputs" / key
    output.mkdir(parents=True, exist_ok=True)
    args = ["docker", "run", "--rm", "--pull=never", "--network", "none","--gpus","device=0",
            "--name","round1-"+key.replace("_","-"),"--read-only","--cap-drop","ALL",
            "--security-opt","no-new-privileges:true","--tmpfs","/tmp:rw,size=2g","--shm-size","1g"]
    for file,target,write in [(CAL/"gpu_stage.py","/scripts/gpu_stage.py",False),
                (CAL/"grid_grammar.py","/scripts/grid_grammar.py",False),
                (RELEASE/"runtime","/code",False),
                (RELEASE/"frozen/plan/protocol.json","/plan/protocol.json",False),
                (RELEASE/"frozen/plan/assets","/assets",False),
                (CAL/"inputs"/kind,"/input",False),(cache,"/modelhub",False),(output,"/output",True)]:
        args += ["--mount",f"type=bind,source={file},target={target}"+("" if write else ",readonly")]
    for variable in ["HF_HUB_CACHE=/modelhub","HF_HOME=/tmp/hf","TRANSFORMERS_OFFLINE=1","HF_HUB_OFFLINE=1",
                    "PYTHONDONTWRITEBYTECODE=1","PYTHONPATH=/code/src:/code/thesis_study",
                    "MKL_NUM_THREADS=4","OPENBLAS_NUM_THREADS=4","OMP_NUM_THREADS=4"]:
        args+=["-e",variable]
    mode="capture" if kind.startswith("calibration") else "json"
    args+=["--entrypoint","python",image,"-B","-u","/scripts/gpu_stage.py",mode,"--model",model,
           "--plan","/plan/protocol.json","--assets","/assets","--input","/input","--output","/output"]
    with (output/"process.log").open("ab") as fp:
        print("start",key,flush=True)
        subprocess.run(args,check=True,stdout=fp,stderr=subprocess.STDOUT)
        print("finished",key,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--job",nargs="+",required=True)
    p.add_argument("--image", help="Rebuilt runtime image, pinned by local ID before use")
    args=p.parse_args()
    image=json.loads((RELEASE/"frozen/plan/protocol.json").read_bytes())["image_id"]
    if args.image:
        image = subprocess.check_output(["docker", "image", "inspect", args.image, "--format", "{{.Id}}"], text=True).strip()
    for job in args.job:
        model, arm = job.split("_",1)
        if model not in ("qwen","llama") or arm not in ("calibration_qa","calibration_nav","json_text","json_raw","json_pca"):
            raise ValueError(job)
        if arm.startswith("json_") and model != "qwen":
            p.error("The constrained navigation study uses Qwen only.")
        run_one(model,arm,args.cache.resolve(),image)
