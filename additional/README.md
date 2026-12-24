# Additional experiments and sensitivity analyses

We ran the additional comparisons on the original held-out families and retrieval queries. Each row in a state-transfer comparison represents one family. In retrieval, the resampling unit is a group of related queries. The follow-up comparisons are exploratory and are reported separately from the original 16 state-transfer tests.

## Reproduce the tables

Run these commands from the repository root in a clean Python 3.12 or 3.13 environment.

```sh
python -m pip install -r requirements-replay.txt
python -B additional/verify.py
```

The checker stops if the inputs, pairings or results disagree. It verifies both archive hashes, checks the source and table copies in this directory against the archives and reruns the analyses on temporary copies. A successful run ends with `All S4 and S5 checks passed.` Use `--keep runs/analysis` to retain the extracted packages in a new directory. The [rerun guide](RERUN.md) covers model inference, PCA fitting, dependencies and data access. The [verification record](VERIFICATION.md) lists the rounds of inference and analysis repeated for v2.

| Question | Analysis code | Results |
| --- | --- | --- |
| How do precision and packet admission affect receiver success? | [S4 paired analysis](s4/state_measurements/verify_state.py), [packet preparation](s4/state_gpu_methods/experiments/state/prepare.py), [S5 common caps](s5/precision/compare_precision.py) | [Qwen](s4/state_measurements/qwen/summary.json), [Llama](s4/state_measurements/llama/summary.json), [precision and admission](s5/precision/EVIDENCE.md) |
| What changes with generated calibration messages? | [Pooled errors](s4/calibration_json_measurements/recompute_tables.py), [equal family weights](s5/calibration/calibration_sensitivity.py) | [Pooled Llama QA](s4/calibration_json_measurements/tables/llama_calibration_qa/summary.json), [eight paired estimates](s5/calibration/calibration_sensitivity.csv) |
| How sensitive is the Llama QA basis to calibration families? | [Five PCA fits](s5/fit_sensitivity/refit.py) | [Design and results](s5/fit_sensitivity/README.md), [320 family measurements](s5/fit_sensitivity/results/per_family.csv) |
| Does lower reconstruction error predict success? | [Family comparisons](s4/offline_measurements/analyze.py) | [Four cells](s4/offline_measurements/pca_summary.csv) |
| Does constraining JSON affect navigation? | [Grammar](s4/calibration_json_measurements/methods/grid_grammar.py), [decoding](s4/calibration_json_measurements/methods/gpu_stage.py) | [384 observations](s4/calibration_json_measurements/tables/json/observations.csv), [route and strict scores](s4/calibration_json_measurements/tables/json/summary.json) |
| Does the retrieval result transfer to another encoder? | [Fresh input run](s4/second_encoder_measurements/rerun_public.py), [rescore](s4/second_encoder_measurements/check_measurements.py) | [1,392 queries](s4/second_encoder_measurements/measurements.csv), [paired scores and intervals](s4/second_encoder_measurements/summary.json) |
| Do length, lexical specificity or packet fit explain the retrieval difference? | [Stratified analysis](s4/offline_measurements/replay_summaries.py) | [30 strata](s4/offline_measurements/retrieval_strata.csv), [15 contrasts](s4/offline_measurements/retrieval_interactions.csv) |
| Can one group of related queries account for a result? | [Group deletion](s5/robustness/component_influence.py) | [12 contrasts](s5/robustness/component_influence_summary.csv), [1,876 deletions](s5/robustness/component_deletions.csv) |
| How do two small-model implementations perform on the private QA task? | [Interlat](s4/interlat_measurements/experiments/interlat/run_qa.py), [XKV](s4/xkv_measurements/run_panel.py) | [Interlat](s4/interlat_measurements/experiments/interlat/qa_heldout/summary.json), [XKV](s4/xkv_measurements/summary.json), [C2C compatibility check](s4/interlat_measurements/experiments/interlat/c2c_smoke/result.json) |

## Reading the results

Under the original Low budget, a fixed-rank packet that exceeded the cap led to the recorded no-message response. Adaptive PCA kept every message position and reduced the number of coefficients until the complete packet fit. Each count below is out of 64 families. The adaptive arm used int4 for Qwen and int8 for Llama.

| Model and task | Fixed int4 | Fixed int8 | Adaptive rank | Text |
| --- | ---: | ---: | ---: | ---: |
| Qwen QA | 53 | 14 | 53 | 55 |
| Qwen navigation | 62 | 6 | 62 | 61 |
| Llama QA | 51 | 20 | 51 | 52 |
| Llama navigation | 48 | 29 | 54 | 50 |

On Llama navigation, adaptive PCA raised success from 29 to 54. It used 58,758.5 bits per message on average. Text used 285 bits and succeeded in 50 families. The difference in success counts alone cannot establish a communication saving. The [paired contrasts](s4/state_measurements/llama/paired_contrasts.json) report uncertainty.

On Qwen navigation at High, constraining JSON raised strict success from 9 to 63 for text and from 10 to 64 for PCA. Successful routes changed from 61 to 63 for text and from 62 to 64 for PCA. Formatting accounted for much of the original gap between the two outcome definitions.

For retrieval, the table gives the mean difference in NDCG@10 between the sign packet and the matched text channel under the same 64-byte cap. A positive value favors the sign packet.

| Dataset | Queries | BGE, 384 | Static encoder, 256 | Static encoder, 384 |
| --- | ---: | ---: | ---: | ---: |
| ArguAna | 989 | +0.0234 | -0.0649 | -0.0396 |
| BRIGHT Biology | 103 | +0.0112 | -0.0178 | -0.0104 |
| SciFact | 300 | -0.0592 | -0.1286 | -0.1027 |

The ArguAna advantage for the BGE sign packet changed direction with the second encoder, even at the same 56-byte packet size. The original BRIGHT Biology interval included zero. The [group deletion ranges](s5/robustness/EVIDENCE.md) describe sensitivity to the observed groups. They are not confidence intervals.

The first-stage Interlat adaptation scored 2/64 for each channel without a cap. The XKV transfer scored 5/64 for the numerical message and 6/64 for generated text. Each comparison used its own smaller model and task adaptation. C2C tested whether a single trained component could process the two cache shapes. It has no task accuracy score. See the [comparison notes](s4/interlat_measurements/experiments/interlat/COMPARISON_NOTES.txt) and [method coverage](s4/xkv_measurements/method_coverage.md).

## Files and provenance

[Supplement S4](../evidence/Supplement_S4.zip) and [Supplement S5](../evidence/Supplement_S5.zip) contain the complete replay packages. The directories here expose the scripts, tables and documentation for browsing. The large arrays, per-episode packets and duplicated study runtime stay in the archives. Run the commands above from the repository root or use the extracted packages for the individual commands in their READMEs.

The public copies omit administrative details and replace machine-specific paths in two offline scripts with explicit arguments. The file hashes and S5 input check reflect those changes. The measured inputs, result tables, inference code and analysis methods are unchanged. The [four S4 inputs used in S5](s5/s4_inputs.json) are checked byte for byte. No model weights are bundled. The [retrieval evidence](s5/robustness/EVIDENCE.md) identifies the data sources and their attribution terms. The [original study](../state_transfer/README.md) describes the synthetic QA and navigation tasks, model access and notices.
