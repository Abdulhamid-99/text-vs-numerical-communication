"""Isolated receiver. Reads its permitted view, supplied wire bytes and public basis."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

from study_worker import load_client, runtime_identity, task_assets
from task_prompts import receiver_parts
from navigation_agent import attach_task_response
from budgetfair.model.pca_transport import receive_projected_packet


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, value):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    os.replace(staging, path)


def run(phase):
    incoming = Path("/input")
    outgoing = Path("/out")
    manifest = (incoming / "input.json").read_bytes()
    binding = sha(manifest)
    data = json.loads(manifest)
    settings = data["settings"]
    rows = [r for r in data["items"] if r["source"] == "new" and
            (r["arm"] == "canary" if phase == "canary" else r["arm"] != "canary")]
    done = 0
    status_file = outgoing / (phase + "_status.json")
    def status(state, **details):
        write(status_file, {"status":state, "input_sha256":binding,"script_sha256":sha(Path(__file__).read_bytes()),
                           "model":data["model"],"requested":len(rows),"completed":done,"time_unix":time.time(),**details})
    try:
        status("loading")
        client, load_seconds = load_client(settings)
        write(outgoing / (phase + "_identity.json"), {"runtime":runtime_identity(client, settings),
              "input_sha256":binding, "load_seconds":load_seconds})
        assets = task_assets(Path("/assets"), settings)
        for row in rows:
            target = outgoing / (row["arm"]+"_"+row["family_id"]+".json")
            packet=(incoming/row["file"]).read_bytes()
            assert sha(packet)==row["packet_sha256"] and len(packet)*8==row["wire_bits"]
            if target.exists():
                old = json.loads(target.read_bytes())
                assert old["input_sha256"] == binding and old["packet_sha256"] == row["packet_sha256"]
                assert old["result"]["status"] == "completed" and old["result"]["output_ids"]
                done += 1
                continue
            public, _ = receiver_parts(client, row["view"])
            started = time.perf_counter()
            response = receive_projected_packet(client, public, packet, assets[row["task"]],
                expected_layer=settings["layer"], expected_dimensions=row["rank"], expected_codec=row["precision"])
            elapsed = time.perf_counter()-started
            assert response["status"] == "completed" and response["output_ids"]
            assert response["packet_sha256"] == row["packet_sha256"] and response["wire_bits"] == row["wire_bits"]
            assert len(response["injections"]) == 1
            result = attach_task_response(row["view"], response)
            write(target, {"input_sha256":binding,"packet_sha256":sha(packet),"model":data["model"],
                    "arm":row["arm"],"family_id":row["family_id"],"task":row["task"],
                    "precision":row["precision"],"rank":row["rank"],"seconds":elapsed,"result":result})
            done += 1
            status("running", family_id=row["family_id"],arm=row["arm"])
            if done < 4 or done % 10 == 0:
                print(data["model"], phase, done, "/", len(rows), "last_seconds",round(elapsed,2),flush=True)
        status("completed")
    except BaseException:
        details = traceback.format_exc()
        write(outgoing / f"{phase}_failure_{time.time_ns()}.json",
              {"input_sha256":binding,"error":details,"completed":done})
        status("failed",error=details)
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase",choices=["canary","main"])
    run(p.parse_args().phase)
