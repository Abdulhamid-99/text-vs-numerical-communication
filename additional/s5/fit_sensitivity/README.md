# Calibration-family sensitivity of the Llama QA basis

The full canonical rank-512 basis produced 29.700% relative squared error after int8 quantization. Training on 24 of the same 32 families increased error to 31.701–31.838% on the same held-out spans. All four reduced fits agreed in direction. This experiment concerns reconstruction in one task and model. It does not measure downstream answer quality.

| Calibration IDs omitted (suffix) | Families fitted | Training token rows | Numerical rank | Training variance retained (%) | Held-out projection RSE (%) | Held-out int8 RSE (%) | Int8 change from full fit (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 32 | 2,014 | 1,671 | 97.123 | 29.654 | 29.700 | 0.000 |
| 00000–00007 | 24 | 1,518 | 1,224 | 99.267 | 31.792 | 31.838 | +2.138 |
| 00008–00015 | 24 | 1,506 | 1,255 | 99.325 | 31.748 | 31.793 | +2.093 |
| 00016–00023 | 24 | 1,498 | 1,251 | 99.310 | 31.730 | 31.776 | +2.076 |
| 00024–00031 | 24 | 1,520 | 1,285 | 99.292 | 31.658 | 31.701 | +2.001 |

## Design and interpretation

We chose Llama QA because it had the highest canonical held-out reconstruction error among the four original model–task combinations. The four blocks were fixed by lexicographic calibration family ID before inspecting perturbation outcomes. Each fit preserved trace order and kept both worlds of each retained family together. Every basis used its own calibration mean and 512 axes. Training widths and token counts were checked before fitting. All five centered training matrices passed the original numerical-rank condition before any evaluation score was computed.

For each fit we projected the same 64 generated-original held-out QA spans (2,045 token rows). After the projection-only calculation we separately encoded, serialized and decoded each span using the study's int8 PCA packet. For both scores the numerator is the sum of squared deviations from the original held-out states. The denominator is the pooled squared distance of those states from the **original full canonical mean**, fixed across fits. Multiplying the ratio by 100 gives the percentage reported above. The full refit reproduced the archived projection and post-packet results to their published precision and was checked against all 64 original per-family measurements.

The reduced fits captured a larger fraction of training variance while incurring larger held-out errors. The full-versus-reduced comparisons jointly vary family count and which families were present. The reduced fits have the same family count but different token counts. Their 0.137 percentage-point spread is descriptive. The experiments share calibration families and evaluation spans, and they yield no population uncertainty interval or estimate of downstream receiver performance. The separate generated-versus-canonical comparison in Supplement S4 used all 32 families.

## Replay from source matrices

Use Python with NumPy and PyTorch. The recorded CPU run used Python 3.13.5, NumPy 2.3.5 and PyTorch 2.10.0 with two numerical threads. It used no model weights, GPU, random seed, or network access. From the directory containing this README, run the following command.

```sh
python -B refit.py --out replay
```

The script restores the 128 original float32 matrices and the frozen mean from `inputs.xz`, checks the per-matrix hashes in `source-index.json`, and repeats all five fits and evaluations. Original captures were exact bfloat16 values widened to float32. The pack stores those bits losslessly and retains the frozen mean in float32. It contains neither model weights nor outcomes. The files in `replay/` correspond to the recorded files in `results/`. On other numerical-library versions, compare pooled percentages to the reported precision. Equivalent SVDs may give different byte hashes.

`results/per_family.csv` has 320 measurements, one per fit and held-out family. The pooled values can be checked without the raw inputs or PyTorch. For each fit, sum `projection_sse` or `quantized_sse`, divide by the sum of `common_den` for its 64 rows and multiply by 100. `results/summary.json` also gives singular values, numerical-rank thresholds, omitted families, and pooled sums.

## Provenance

- The fitting function in `canonical_fit.py` was extracted unchanged from `state_transfer/runtime/thesis_study/calibrate_probe.py` (original file SHA-256 `471e6f146d77566afb3303a1fb935c684b73503c19997fa48081d0c0e02acd14`). The two packet modules in `comm/` are the original study files. They implement projection, int8 encoding, serialization, decoding and reconstruction. These files are also in the study repository at revision `67d48b831f5488c86ae36a8fc97a7939dbc5fe73`.
- `full_reference.csv` is the unchanged file `tables/llama_calibration_qa/observations.csv` in `calibration_json_measurements.zip` in Supplement S4. Its SHA-256 is `b43202104c4e8f9ad25ec18d9adf0da808af54232e443d0821bd9eb97e503395`.
- `source-index.json` records SHA-256 digests of the sealed calibration and held-out manifests, traces, frozen asset, frozen mean, each original state file, and each restored C-order float32 matrix. The packed input SHA-256 is `edc895ee5f840483d2f3c00fe7f3e67bc2fad07d5feba9f0bf44cabb1d55ec31` (19,717,076 bytes).
- To compare the pack against a copy of the complete original traces, use the following command, replacing the three paths with the original locations. All source hashes and the archived packet lengths are verified.

```sh
python -B inputs_pack.py --verify --canonical PATH/probes/llama_pca_dev4 --heldout PATH/results/heldout_v3 --basis PATH/frozen/plan/assets/llama_private_multidocument_qa_v1_basis.npz
```
