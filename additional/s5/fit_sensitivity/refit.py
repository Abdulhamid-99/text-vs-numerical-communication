"""Refit five canonical Llama QA PCA bases and evaluate identical held-out spans."""
import argparse
import csv
import hashlib
import io
import json
import os
import platform
import sys
import tempfile
from pathlib import Path

# Set these before loading numeric libraries. PyTorch receives the same limit.
for v in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"]:
    os.environ[v] = "2"
import numpy as np
import torch

from canonical_fit import fit_pca
from comm.pca_packet import encode_projected, load_asset, reconstruct

HERE = Path(__file__).resolve().parent
RANK = 512
WIDTH = 4096
LAY = 0
S4_REF_SHA256 = "b43202104c4e8f9ad25ec18d9adf0da808af54232e443d0821bd9eb97e503395"


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def per_family_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(cal, held, frozen_mean, out):
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=True)
    require(frozen_mean.shape == (WIDTH,) and frozen_mean.dtype == np.float32, "Wrong frozen mean")
    ids = sorted({m["family"] for m, _ in cal})
    require(len(ids) == 32 and len(cal) == 64, "Expected 32 calibration families, each in two worlds")
    require({(m["family"], m["variant"]) for m, _ in cal} ==
            {(f, v) for f in ids for v in ("original", "alternate")}, "Incomplete calibration pairing")
    require(sorted(m["family"] for m, _ in held) == [f"heldout_qa_{i:05d}" for i in range(64)]
            and all(m["variant"] == "original" for m, _ in held), "Wrong held-out evaluation set")
    require(not set(ids) & {m["family"] for m, _ in held}, "Split overlap")
    require(all(x.dtype == np.float32 and x.ndim == 2 and x.shape[1] == WIDTH and np.isfinite(x).all()
                for _, x in cal+held), "Invalid source matrix")
    folds = {"full32": []}
    folds.update({f"omit_block_{i+1}": ids[8*i:8*(i+1)] for i in range(4)})
    fit_stats, assets = {}, {}
    # Preflight every shape before any fit, then check all five numerical ranks
    # before examining any reconstruction result. Training order follows trace order.
    sets = {k: [x for m, x in cal if m["family"] not in omit] for k, omit in folds.items()}
    for k, arrs in sets.items():
        require(sum(len(x) for x in arrs) > RANK and WIDTH > RANK, f"Insufficient tokens or width for {k}")
    with tempfile.TemporaryDirectory(prefix="pca-sensitivity-", dir=out) as td:
        for k, arrs in sets.items():
            x = np.concatenate(arrs)
            mean, components, stats = fit_pca(x, RANK)
            s = np.asarray(stats["singular_values"], dtype=np.float64)
            tol = float(np.finfo(np.float64).eps*max(x.shape)*s[0])
            nr = int(np.count_nonzero(s > tol))
            require(nr >= RANK and s[RANK-1] > tol, f"Rank failed for {k}")
            if k == "full32":
                require(np.array_equal(mean, frozen_mean), "Full-training mean differs from archived mean")
            p = Path(td)/(k+".npz")
            np.savez(p, mean=mean, components=components, layer=np.asarray(LAY, dtype=np.int32),
                     schema=np.asarray(1, dtype=np.int32))
            assets[k] = load_asset(p, expected_sha256=sha(p))
            fit_stats[k] = dict(families=32-len(folds[k]), spans=len(arrs), rows=len(x), width=WIDTH,
                                omitted_families=folds[k], numerical_rank=nr,
                                singular_value_1=float(s[0]), singular_value_512=float(s[RANK-1]),
                                rank_tolerance=tol, calibration_variance_retained_pct=
                                100*stats["cumulative_explained_variance"][RANK-1],
                                stored_basis_sha256=sha(p))
            print(f"{k}: {len(arrs)} training spans, {len(x)} rows, numerical rank {nr}", flush=True)
    # All assets have passed the original orthonormality and numerical-rank tests.
    ref_path = HERE/"full_reference.csv"
    require(sha(ref_path) == S4_REF_SHA256, "S4 family table hash mismatch")
    ref = {r["family"]: r for r in csv.DictReader(io.StringIO(ref_path.read_text(encoding="utf-8")))}
    require(len(ref) == 64, "Incomplete S4 baseline")
    rows = []
    for k, asset in assets.items():
        mu, axes = asset.mean.astype("float64"), asset.components.astype("float64")
        for m, state in sorted(held, key=lambda z:z[0]["family"]):
            f = m["family"]
            x = state.astype("float64")
            proj = ((x - mu) @ axes.T) @ axes + mu
            bits = encode_projected(state, asset, dimensions=RANK, codec="int8")
            recon, _ = reconstruct(bits, asset, expected_dimensions=RANK, expected_codec="int8")
            row = dict(fit=k, family=f, token_rows=len(x), wire_bits=8*len(bits),
                       common_den=float(np.square(x-frozen_mean).sum()),
                       projection_sse=float(np.square(x-proj).sum()),
                       quantized_sse=float(np.square(x-recon.astype("float64")).sum()))
            require(len(x) == int(ref[f]["token_rows"]) and row["wire_bits"] ==
                    m["wire_bits"] == int(ref[f]["wire_bits"]), f"{f} span or packet length differs")
            np.testing.assert_allclose(row["common_den"], float(ref[f]["common_den"]), rtol=1e-12)
            if k == "full32":
                np.testing.assert_allclose(row["projection_sse"], float(ref[f]["canonical_projection"]), rtol=2e-6)
                # Small BLAS/SVD changes can round individual coefficients at a tie.
                np.testing.assert_allclose(row["quantized_sse"], float(ref[f]["canonical_quantized"]), rtol=2e-5)
            rows.append(row)
    for k, stats in fit_stats.items():
        rr = [r for r in rows if r["fit"] == k]
        require(len(rr) == len({r["family"] for r in rr}) == 64, "Incomplete evaluation")
        den = sum(r["common_den"] for r in rr)
        stats["heldout_families"] = len(rr)
        stats["heldout_token_rows"] = sum(r["token_rows"] for r in rr)
        stats["common_den"] = den
        for field in ("projection", "quantized"):
            total = sum(r[field+"_sse"] for r in rr)
            rse = 100 * total / den
            if k == "full32":
                require(round(rse,3) == {"projection":29.654, "quantized":29.700}[field],
                        f"Full fit failed to reproduce {field} baseline")
            stats[field+"_sse"] = total
            stats[field+"_rse_pct"] = rse
            stats[field+"_minus_full_pp"] = rse - fit_stats["full32"][field+"_rse_pct"]
    per_family_table(out/"per_family.csv", rows)
    dump(out/"summary.json", dict(model="meta-llama/Llama-3.1-8B-Instruct", task="private_multidocument_qa_v1",
                                  protocol_sha256=sha(HERE/"protocol.json"),
                                  s4_reference_sha256=S4_REF_SHA256, layer=LAY, dimensions=RANK,
                                  coefficient_codec="int8", fits=fit_stats))
    dump(out/"environment.json", dict(python=platform.python_version(), numpy=np.__version__,
                                      torch=str(torch.__version__), device="cpu", torch_threads=torch.get_num_threads(),
                                      random_seed=None, solver="torch.linalg.svd(float64,full_matrices=False)"))
    for k, s in fit_stats.items():
        print(f"{k}: {s['quantized_rse_pct']:.6f}% int8 RSE ({s['quantized_minus_full_pp']:+.6f} pp)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=HERE/"source-index.json")
    parser.add_argument("--pack", type=Path, default=HERE/"inputs.xz")
    parser.add_argument("--out", type=Path, default=HERE/"replay")
    args = parser.parse_args()
    from inputs_pack import load_inputs
    run(*load_inputs(args.index, args.pack), args.out)
