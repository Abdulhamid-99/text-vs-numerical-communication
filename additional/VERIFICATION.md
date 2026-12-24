# Checks for v2

We compared the code and measurements in this release with the archived experiment outputs on 24 December 2026. A rerun of a model tests the inference path. A replay of a result table tests the analysis given its recorded inputs. The distinction matters when a table combines new responses with earlier observations.

| Check | Records or inputs | What matched |
| --- | --- | --- |
| Offline replay | All five supplements and the original study checks | The complete checker passed on Windows with Python 3.13 and in a Linux container with Python 3.12, no network and a read-only root filesystem. All 13 integrity and grammar tests passed. |
| Precision and adaptive rank | 256 original sender captures across both models and tasks | Regenerating the packets from the sealed captures reproduced all 516 binary files and both receiver manifests exactly. |
| Receiver inference | Four control calls followed by 128 Qwen and 200 Llama interventions | All 332 calls matched on receiver input token IDs, transmitted bytes by digest, output token IDs and answers. The two sets of family scores, paired contrasts and summaries matched byte for byte. Another 184 unmodified packets reused their original responses. |
| Calibration and navigation input preparation | Original v1 packets and public synthetic views | The 192 packets and five input manifests matched those prepared from the original archive byte for byte. They bind the seven calibration and navigation jobs. |
| Calibration on generated messages | Four raw capture sets and the canonical reference data | The four observation tables and their summaries matched byte for byte with three CPU threads. The oracle agreement and token coverage diagnostics matched as well. |
| Constrained navigation | Saved free and constrained responses | All 12 anchor token sequences matched. Independent grading from public inputs and recorded responses reproduced all 384 observation rows. The full trace analysis reproduced the table and summary. |
| Reconstruction errors and query strata | 256 model and family pairs, 1,392 test queries and 412 development queries | Rebuilding from the original source records reproduced all six CSVs. A separate check verified 2,784 original rankings and message lengths. |
| Second encoder | Fresh encoding of 1,392 queries and 69,918 document entries | The three packet sets and four top-ten lists per query matched by ordered digests, covering 4,176 packets and 5,568 rankings. |
| Interlat | Fresh inference on 64 QA families, both worlds and the oracle control | All 128 text and 128 latent packets matched. The score files, intervals, episode table and summaries matched. The separate C2C compatibility test reproduced the recorded projector result. |
| XKV | Fresh inference on 64 QA families with the pinned translator | Both worlds matched on all 256 text and numerical packets and receiver answers. The 128 intact-cache checks passed. |
| Llama QA refit | Five new fits from the calibration and held-out arrays in S5 | The 320-row per-family CSV matched byte for byte. |
| Retrieval sensitivity | Three datasets and twelve contrasts | Recalculation reproduced all 1,876 group deletions and their summaries. |

The calibration and constrained-decoding checks used the archived model outputs. The repository includes the observations, prompts, inference methods and a [public reconstruction of the worker inputs](public_inputs.py). The full original source tensors for all four model and task pairs are outside the compact release. The separate S5 refit includes the arrays it needs.

The [rerun guide](RERUN.md) gives the commands for each check. The [results index](README.md) links the inputs and tables. The checks concern implementation and reproducibility on the same observations. They do not provide an independent test sample.
