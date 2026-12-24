"""Restore the public, revision-pinned sources and weights used in this comparison."""
from pathlib import Path
import argparse
import hashlib
import subprocess

from huggingface_hub import snapshot_download

HERE = Path(__file__).resolve().parent


def fetch_git(name, repository, commit):
    target = HERE / name
    if not target.exists():
        subprocess.run(["git","clone","--filter=blob:none","--no-checkout",repository,str(target)],check=True)
        subprocess.run(["git","-C",str(target),"checkout","--detach",commit],check=True)
    current = subprocess.check_output(["git","-C",str(target),"rev-parse","HEAD"],text=True).strip()
    if current != commit:
        raise ValueError(f"Unexpected revision in {target}: {current}")


def fetch_model(name, repo, revision, patterns, verify):
    path = HERE / name
    snapshot_download(repo,revision=revision,allow_patterns=patterns,local_dir=path)
    for filename, expected in verify.items():
        with (path/filename).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=expected:
                raise ValueError(f"Hash mismatch in {filename}")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--c2c-check",action="store_true")
    args=parser.parse_args()
    fetch_git("upstream","https://github.com/XiaoDu-flying/Interlat.git","a6e0dcab2adbf0fe59d50493b6316402d54e5a2d")
    ordinary=["config.json","generation_config.json","model.safetensors","tokenizer.json","tokenizer_config.json","vocab.json","merges.txt"]
    fetch_model("sender_base","Qwen/Qwen2.5-0.5B-Instruct","7ae557604adf67be50417f59c2c2f167def9a775",ordinary,
                {"model.safetensors":"fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"})
    fetch_model("candidate_export","dwadca/interlat-model","2f7f964240c824df71ca1e05516964551103ae1a",
                ordinary+["hidden_mha_state.pt","added_tokens.json","special_tokens_map.json","prepended_config.json","trainer_state.json"],
                {"model.safetensors":"33050929b72505fc30c22ba85540e4216774bc0d092a829a7062c0d473529841",
                 "hidden_mha_state.pt":"2326ddc96f1d987ac7cb739253abb367ab12e3c50e61854c0f70868e780d4a42"})
    if args.c2c_check:
        from huggingface_hub import hf_hub_download
        from shutil import copyfile
        import json
        fetch_git("upstream_c2c","https://github.com/thu-nics/C2C.git","5eac72b90faf7b3dc2638e874fe7cba1e74c8bcf")
        fetch_model("receiver_base","Qwen/Qwen3-0.6B","c1899de289a04d12100db370d81485cdf75e47ca",ordinary,{})
        subfolder="qwen3_0.6b+qwen2.5_0.5b_Fuser/final"
        dest=HERE/"c2c_smoke"
        dest.mkdir(exist_ok=True)
        for name in ["projector_0.pt","projector_0.json","projector_config.json"]:
            path=hf_hub_download("nics-efc/C2C_Fuser",name,subfolder=subfolder,revision="f01fc3258b305e280e04c7238f4f2cf31b7dc70d")
            copyfile(path,dest/name)
