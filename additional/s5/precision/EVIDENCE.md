# Coefficient precision and packet admission

We compared the two recorded receiver outcomes for the same generated-original message within each held-out family. Both codecs used the same 512-component PCA basis, message positions, injection layer, receiver context and greedy decoding within a model and task. The precision change affects the transmitted PCA coefficients. Both models used 8-bit weights. A family contributed once per model and task, and the models evaluated the same 64 families per task.

## When all packets are delivered

| Model and task | Int4 successes | Int8 successes | Successful only at int4 | Successful only at int8 | Int4 minus int8 in percentage points (pointwise 95% interval) |
|---|---:|---:|---:|---:|---:|
| Qwen QA | 53 | 53 | 2 | 2 | 0.00 (−11.84 to 11.84) |
| Qwen navigation | 62 | 61 | 1 | 0 | 1.56 (−6.60 to 9.56) |
| Llama QA | 51 | 51 | 3 | 3 | 0.00 (−13.69 to 13.69) |
| Llama navigation | 48 | 52 | 2 | 6 | −6.25 (−20.55 to 9.09) |

Equal QA totals conceal changes in opposite directions on four Qwen families and six Llama families. The conservative paired-discordance intervals from S4 include zero in all four cells. These exploratory outcomes leave both small gains and small losses plausible. There was no equivalence margin.

## When the two models face the same bit cap

We reapplied **both** development-derived cutoffs for each task to **both** models. For each codec and family, a complete packet within the cap receives its observed High outcome. A larger packet receives the paired no-message outcome. This analysis uses recorded packet lengths and observed responses without new inference or selection of a cutoff by its performance. The entries below give counts for Qwen / Llama, each out of 64. A policy success may occur without any packet being sent.

| Task | Common cap (bits) | Int4 admissions | Int8 admissions | Int4 policy successes | Int8 policy successes |
|---|---:|---:|---:|---:|---:|
| QA | 108,714 | 64 / 64 | 15 / 16 | 53 / 51 | 14 / 15 |
| QA | 124,202 | 64 / 64 | 25 / 25 | 53 / 51 | 22 / 20 |
| Navigation | 53,936 | 64 / 63 | 7 / 8 | 62 / 48 | 6 / 7 |
| Navigation | 62,642 | 64 / 64 | 34 / 31 | 62 / 48 | 33 / 29 |

At eight bits, the two models agreed on admission for 63/64 families at the smaller QA cutoff, all 64 at the larger QA cutoff, 63/64 at the smaller navigation cutoff and 61/64 at the larger navigation cutoff. The original model-specific cutoffs had yielded differences of 10 QA and 24 navigation admissions between Qwen and Llama. Equalizing the threshold reduced the absolute differences to at most three across these four comparisons. Llama QA illustrates the distinction between delivery and task outcome. At 108,714 bits, 13 successes came from 16 admitted eight-bit packets and two from 48 blocked cases. At 124,202 bits the corresponding counts were 19/25 and 1/39. No other model/task cell had a successful fallback at these caps.

At each model's original Low cutoff, the int4-only/int8-only **success** counts were 39/0 (Qwen QA), 56/0 (Qwen navigation), 33/2 (Llama QA) and 22/3 (Llama navigation). Within the subset that admitted both codecs, these discordances were 0/0, 0/0, 1/2 and 1/3. Most of the four-bit policy advantage arose on families where the eight-bit packet was blocked. Conditioning on admission selects families by packet length. Those subset counts do not estimate a precision effect on an unselected population.

The cutoffs were inherited from the development design, and the same held-out families contribute at both cutoffs. This sensitivity analysis does not provide independent replication. Common caps remove one cross-model difference. Tokenization, generated messages, state distributions, fitted bases and receivers can still differ. Findings apply to these fixed-rank interfaces, checkpoints and synthetic tasks.

## Reproduction

Run `python compare_precision.py --input PATH_TO_Supplement_S4.zip --output precision_results.json --check` from the directory containing this script and the supplied JSON. The input may also be the inner `state_measurements.zip`. The script uses only the Python standard library. Omit `--check` to generate a fresh JSON. The program verifies the archived state package SHA-256 and every member listed in its manifest, checks the original Low policy and matches the eight original paired contingency tables to S4. Its new outputs include common-cap results, complete paired counts partitioned by codec admission, and cross-model admission discordances for the same families.

The inputs are `qwen/paired_families.csv` and `llama/paired_families.csv` in Round 1 Supplement S4's `state_measurements.zip` (SHA-256 `84e862f760c5cb0421cb4a4d981525767157df41fa06e3e670df1684ce7ae1a4`). The exploratory pointwise intervals in the first table are the S4 intervals with their direction expressed as int4 minus int8. The code pins the underlying state archive, so it can also operate on a repackaged outer supplement with unchanged state measurements.
