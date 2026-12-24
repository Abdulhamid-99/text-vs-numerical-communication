# Supplement S5

**Precision, calibration and retrieval sensitivity analyses**

S5 adds paired comparisons of coefficient precision, two checks of PCA calibration, and a group-deletion analysis of retrieval. The code, per-family or per-query inputs used for the checks, and result tables are grouped by analysis below. S5 is an additional supplement and leaves S1–S4 unchanged.

## Reproduce the recorded results

Extract this ZIP and run the following commands from the extracted directory. The standard replay uses Python and NumPy. It was tested with Python 3.13.5 and NumPy 2.3.5. NumPy is the only external package for the standard replay. The analyses run locally without a model service, a GPU or access to the authors' workspace.

```sh
python -m pip install -r requirements.txt
python verify.py
```

The verifier checks the SHA-256 manifest, regenerates the precision, equal-family and retrieval tables, and recalculates the five pooled fit estimates from the family measurements. Fresh outputs go into a temporary directory. It leaves the reference files unchanged. To check the four reused inputs, point the verifier to the public S4 ZIP or the archived S4 bundle. The example assumes the two ZIPs sit beside the extracted S5 directory.

```sh
python verify.py --s4 ../Supplement_S4.zip
```

To repeat the five PCA fits from the raw state arrays, run the commands below. They add PyTorch and use the CPU. All 128 activation matrices and the original centering vector are included in the lossless input package. The verifier checks all individual reconstruction results against the released family rows and the pooled levels to 0.001 percentage points. Different numerical libraries may produce small floating-point differences.

```sh
python -m pip install -r requirements-refit.txt
python verify.py --refit
```

## Find a result

| Directory | Material | Where to start |
| --- | --- | --- |
| `precision/` | Matched int4/int8 results on the same families and replay of both development-derived caps for both models. The JSON includes the admission breakdown and no-message fallback outcomes. | `EVIDENCE.md` and `precision_results.json` |
| `calibration/` | Equal-family reconstruction differences for canonical versus generated calibration fits. Eight estimates are accompanied by paired resampling intervals, signed family counts and the original pooled contrasts. | `calibration_evidence.md` and `calibration_sensitivity.csv` |
| `robustness/` | Deletion of each observed dependency component with the paired scores held fixed. Twelve summary rows cover three datasets. The detailed table records 1,876 comparisons. | `EVIDENCE.md` and `component_influence_summary.csv` |
| `fit_sensitivity/` | Full canonical Llama QA calibration fit and four refits, each omitting one group of eight calibration families. Each fit uses the same 64 held-out messages. | `README.md` and `results/summary.json` |

The numerical precision comparisons use complete packet sizes and paired outcomes already recorded in S4. Equal-family calibration contrasts use the same held-out state measurements as the pooled contrasts. The retrieval analysis reuses the recorded query scores and component memberships. No new receiver inference or retrieval rankings were generated for these checks. A component-deletion range is a sensitivity diagnostic. It has no assigned confidence level.

## Source integrity and attribution

`s4_inputs.json` maps each reused S4 file to its archive member chain and SHA-256 digest. The included `state_measurements.zip` and `calibration_json_measurements.zip` are unchanged members of S4. The refit baseline `full_reference.csv` is an unchanged table from the calibration measurements ZIP. The retrieval input `measurements.csv` is an unchanged member of S4's `second_encoder_measurements.zip`. The retrieval evidence note records dataset origins and the original CC BY-SA 4.0 and CC BY 4.0 attributions. Instructions inside unchanged S4 input archives describe the earlier analyses.

`SHA256.json` covers every distributed file except the manifest itself. Readers can run each analysis separately using the instructions in its directory.
