"""Prepare a new inference directory without copying any measured answers or weights."""
import argparse
import shutil
import tempfile
from pathlib import Path

from packages import HERE, copy_runtime, require, unpack


def prepare(name, output):
    require(not output.exists(), f"Choose a new directory. Already exists: {output}")
    with tempfile.TemporaryDirectory(prefix="prepare-study-") as d:
        work = Path(d)
        unpack(work)
        output.mkdir(parents=True, exist_ok=False)
        s4 = work / "s4"
        experiments = output / "experiments"
        if name == "interlat":
            base = s4 / "interlat_measurements"
            shutil.copytree(base / "code", output / "code")
            target = experiments / "interlat"
            shutil.copytree(base / "experiments/interlat", target,
                            ignore=shutil.ignore_patterns("qa_heldout", "c2c_smoke"))
        else:
            copy_runtime(output / "code")
            if name == "state":
                target = experiments / "state"
                shutil.copytree(s4 / "state_gpu_methods/experiments/state", target)
            elif name == "calibration":
                target = experiments / "calibration_json"
                shutil.copytree(s4 / "calibration_json_measurements/methods", target)
                launcher = experiments / "state/launch_calibration_json.py"
                launcher.parent.mkdir()
                shutil.copyfile(HERE / launcher.name, launcher)
            elif name == "xkv":
                target = experiments / "baseline_coverage"
                target.mkdir(parents=True)
                for member in ("run_panel.py", "protocol.json"):
                    shutil.copyfile(s4 / "xkv_measurements" / member, target / member)
            else:
                raise ValueError(name)
        print(f"Prepared {target}. Follow the corresponding instructions in additional/RERUN.md.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["state", "calibration", "interlat", "xkv"])
    parser.add_argument("output", type=Path, help="A new, empty run location, e.g. runs/state")
    args = parser.parse_args()
    prepare(args.study, args.output.resolve())
