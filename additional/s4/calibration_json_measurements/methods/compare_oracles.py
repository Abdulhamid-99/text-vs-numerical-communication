"""Are generated and oracle spans actually different on the same held-out original world?"""
import argparse
from pathlib import Path
from analyze import read, readlines, sha, table, write


def compare(archive, output):
    manifest = read(archive/"artifact_manifest.json")["files"]
    observations = []
    summary = {}
    for model in ["qwen","llama"]:
        stage = archive/(model+"_sender")/"runtime/stage"
        index = stage/"encodings.jsonl"
        assert sha(index) == manifest[index.relative_to(archive).as_posix()]["sha256"]
        by_case = {}
        for row in readlines(index):
            if row["variant"] == "original":
                sub = by_case.setdefault((row["task"],row["family_id"]),{})
                assert row["kind"] not in sub
                path = stage/row["array_file"]
                sub[row["kind"]]=sha(path)
                assert sub[row["kind"]] == row["array_file_sha256"] == manifest[path.relative_to(archive).as_posix()]["sha256"]
        assert len(by_case) == 128
        for (task,fid),pairs in sorted(by_case.items()):
            assert set(pairs)=={"generated","oracle"}
            observations.append({"model":model,"task":task,"family_id":fid,
                                 "identical":pairs["generated"]==pairs["oracle"],"generated_sha256":pairs["generated"],
                                 "oracle_sha256":pairs["oracle"]})
        summary[model]={}
        for task in sorted({k[0] for k in by_case}):
            subset=[r for r in observations if r["model"]==model and r["task"]==task]
            assert len(subset)==64
            summary[model][task]={"n":64,"byte_identical_source_arrays":sum(r["identical"] for r in subset)}
    write(output/"summary.json",summary)
    table(output/"observations.csv",observations)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    compare(a.archive,a.output)
