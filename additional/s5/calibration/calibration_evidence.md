# Calibration source and held-out reconstruction error

The unit of analysis is one generated message in the original world of one held-out family. Each of the four model and task combinations has 64 paired messages. Both bases see exactly the same message at evaluation. They differ in whether the sender encoded the canonical text or its own generated text during calibration.

## How the bases were fitted

For each model and task separately, the fitting code concatenated the token-state rows from both worlds of 32 calibration families, centered each hidden dimension and performed an exact singular value decomposition on the CPU in float64. The stored mean and the first 512 right singular vectors were float32. The largest absolute loading in each vector was oriented positive. The frozen layer was block 0. Qwen encoded the coefficients with signed four-bit quantization and Llama with signed eight-bit quantization, using a separate scale per token row. Families used to fit a basis were disjoint from the held-out families. All 64 generated calibration messages were usable in every cell.

| Model and task | Generated messages exactly matching canonical text | Canonical token rows | Generated token rows |
|---|---:|---:|---:|
| Qwen QA | 64/64 | 2,020 | 2,020 |
| Qwen navigation | 57/64 | 993 | 1,022 |
| Llama QA | 61/64 | 2,014 | 1,999 |
| Llama navigation | 48/64 | 993 | 1,031 |

## What changes when each family receives equal weight?

For family *i*, let *Dᵢ* be the sum of squared deviations of its held-out state array from the frozen canonical calibration mean. Let *Gᵢ* and *Cᵢ* be reconstruction sums of squared error under the generated and canonical bases. The contrast for one family is 100(*Gᵢ* − *Cᵢ*)/*Dᵢ* percentage points. The table reports the mean of these 64 contrasts. The published pooled contrast is 100 Σ(*Gᵢ* − *Cᵢ*)/Σ*Dᵢ*, which gives more weight to families with larger *Dᵢ*. Both definitions use the same canonical mean.

| Model and task | Endpoint | Mean change (pp) | Descriptive 95% interval (pp) | Median change (pp) | Families with lower / tied / higher error |
|---|---|---:|---|---:|---:|
| Qwen QA | Projection | 0.000 | [0.000, 0.000] | 0.000 | 0 / 64 / 0 |
| Qwen QA | Quantized | 0.000 | [0.000, 0.000] | 0.000 | 0 / 64 / 0 |
| Qwen navigation | Projection | −0.008 | [−0.020, +0.003] | +0.006 | 13 / 0 / 51 |
| Qwen navigation | Quantized | +0.720 | [+0.678, +0.762] | +0.717 | 0 / 0 / 64 |
| Llama QA | Projection | −0.056 | [−0.132, +0.005] | −0.033 | 47 / 0 / 17 |
| Llama QA | Quantized | −0.056 | [−0.133, +0.005] | −0.034 | 47 / 0 / 17 |
| Llama navigation | Projection | −0.281 | [−0.589, −0.053] | −0.011 | 45 / 0 / 19 |
| Llama navigation | Quantized | −0.283 | [−0.590, −0.055] | −0.014 | 46 / 0 / 18 |

The interval uses the 2.5th and 97.5th percentiles of 20,000 resampled means. Resampling draws 64 families with replacement within a cell and retains the pairing between bases (NumPy PCG64, seed 4756211). Differences within 0.000001 percentage points count as ties for the signed tallies alone. Values shown as zero for Qwen QA are below rounding precision.

The mean post-quantization change retains the direction of the pooled result in both navigation cells. For Llama navigation the median change was −0.0145 points, with individual changes from −6.309 to +0.098. The reduction in the mean is therefore larger than the change for a typical family. For Qwen navigation, post-quantization error rose in every family even though mean projection error decreased slightly before quantization. The resampling intervals describe variation across these held-out families with fixed fitted bases. They do not propagate uncertainty from selecting the calibration families or establish an effect on receiver accuracy. The endpoints measure squared state reconstruction error, and the model-specific coefficient precisions prevent attributing a between-model contrast to the model alone.

## Reproduction

Run `python calibration_sensitivity.py Supplement_S4.zip --output calibration_sensitivity.csv` with Python and NumPy. The script also accepts the extracted measurement directory, the inner `calibration_json_measurements.zip`, or the submitted `Supplements_S1-S4.zip`. The input consists of `tables/{model}_calibration_{task}/observations.csv` and the companion `summary.json` in the inner ZIP. Its SHA-256 is `8e3cd8f1be21d66765fd4e7212c73ba362c1b6ce8e43a20f7e90ff63929bd6e3`. The script verifies the source files against their S4 manifest and reproduces both pooled endpoint contrasts and their intervals before computing the equal-family estimates. The CSV also gives calibration-arm means, quartiles, extrema, direction counts and the pooled reference contrast.

An independent matrix recalculation in all four cells used the original sender arrays in the sealed `heldout_v3` archive, the canonical assets under `code/state_transfer/frozen/plan/assets` and `generated_basis.npz` in each Round 1 calibration results directory. The Round 1 audit script `audit/check_calibration_decoding_raw.py` passed for all 256 model–task–family rows. The held-out archive manifest SHA-256 is `0c78f430fc002805ae52f7091427247d1d77bdab04e89a2b9e044597244bb676`. Independent standard-library calculations also recovered all eight equal-family means, medians and direction counts. The exact-match counts and generated token-row totals were verified against the 256 hashed calibration records and arrays.
