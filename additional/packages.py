"""Validate the public supplement archives and their browsable source and table copies."""
import hashlib
import io
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCHIVES = {
    "Supplement_S4.zip": "6f4c14aa53c99a7267bc839af630545ba0775ee1cebd6bee8276abd7623ec605",
    "Supplement_S5.zip": "7917d32bf11c7fb32661fa0c8eb12879ed107ff12f60c4315378df8eee00975d",
}
MANIFESTS = {
    "calibration_json_measurements": "SHA256.json",
    "interlat_measurements": "SHA256SUMS.json",
    "second_encoder_measurements": "SHA256SUMS.txt",
    "state_gpu_methods": "manifest.json",
    "state_measurements": "manifest.json",
    "xkv_measurements": "manifest_sha256.json",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_manifest(folder, name):
    manifest = folder / name
    if manifest.suffix == ".txt":
        pairs = [line.split("  ", 1) for line in manifest.read_text(encoding="utf8").splitlines()]
        hashes = {member: checksum for checksum, member in pairs}
    else:
        hashes = read(manifest)
    files = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    require(set(hashes) == files - {name}, f"Incomplete manifest in {folder.name}")
    for item, expected in hashes.items():
        require(digest((folder / item).read_bytes()) == expected, f"Changed file in {folder.name}: {item}")


def extract(data, dest):
    # The outer archive bytes are pinned before any extraction or execution.
    with ZipFile(io.BytesIO(data)) as z:
        names = z.namelist()
        require(len(set(n.casefold() for n in names)) == len(names), "Duplicate archive entries")
        for name in names:
            require("\\" not in name and ":" not in name and ".." not in name.split("/")
                    and not name.startswith("/"), f"Unsafe archive entry {name}")
        z.extractall(dest)


def browse_file(path):
    # Large or per-episode inputs stay in the archives. The shared runtime is
    # already tracked in state_transfer/ and is checked separately below.
    return (path.suffix not in {".zip", ".xz", ".latent", ".text", ".bin", ".pyc"}
            and not {"inputs_v1", "code", "sender", "receiver", "oracle_sender",
                     "oracle_receiver", "__pycache__"}.intersection(path.parts))


def check_copies(work):
    count = 0
    for group in ("s4", "s5"):
        directory = work / group
        for p in directory.rglob("*"):
            local = p.relative_to(directory)
            if not p.is_file() or not browse_file(local):
                continue
            copy = HERE / group / local
            require(copy.is_file() and p.read_bytes() == copy.read_bytes(),
                    f"Missing or changed source or table: {group}/{local.as_posix()}")
            count += 1
    payload = work / "s4/interlat_measurements/code"
    for p in payload.rglob("*"):
        if p.is_file():
            relative = p.relative_to(payload)
            require((ROOT / relative).read_bytes() == p.read_bytes(),
                    f"Interlat runtime differs from the study checkout: {relative}")
    return count


def unpack(work):
    for name, expected in ARCHIVES.items():
        data = (ROOT / "evidence" / name).read_bytes()
        require(digest(data) == expected, f"SHA-256 mismatch for {name}")
        extract(data, work / ("s4" if name == "Supplement_S4.zip" else "s5"))
    bundles = list((work / "s4").glob("*.zip"))
    require({p.stem for p in bundles} == set(MANIFESTS) | {"offline_measurements"},
            "Unexpected S4 package inventory")
    for bundle in bundles:
        folder = bundle.with_suffix("")
        extract(bundle.read_bytes(), folder)
        if folder.name in MANIFESTS:
            check_manifest(folder, MANIFESTS[folder.name])
    check_manifest(work / "s5", "SHA256.json")
    count = check_copies(work)
    print(f"Checked both archive hashes, seven S4 packages and {count} source and table copies.",
          flush=True)


def copy_runtime(target):
    """Copy only the public runtime, grading data and recorded original answers."""
    for folder in ("state_transfer/runtime", "state_transfer/frozen"):
        shutil.copytree(ROOT / folder, target / folder,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".venv", ".git"))
    (target / "state_replay").mkdir(parents=True)
    shutil.copyfile(ROOT / "state_replay/observations.zip", target / "state_replay/observations.zip")
