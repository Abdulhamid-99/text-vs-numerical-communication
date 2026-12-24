# Journal supplements

The five supplements accompany *Text and Numerical Representations Under Shared Communication Budgets*. S1, S2 and S3 are unchanged from the November release. S4 covers additional comparisons and S5 examines their sensitivity. The [v2 index](../additional/README.md) links the public code and measurements for the two additions.

## S4 and S5

From the repository root, install `requirements-replay.txt` and run `python -B additional/verify.py`. It reads [S4](Supplement_S4.zip) and [S5](Supplement_S5.zip), compares them with the browsable files and reruns the analyses on temporary copies. See the [rerun guide](../additional/RERUN.md) for details on inference and data access.

The public archives omit administrative identifiers and use explicit path arguments in two offline scripts. Their archive digests differ from the manuscript copies. The observation tables, packet files, numerical inputs and reported results are unchanged. The S5 verifier recognizes both S4 archive hashes and checks all four shared inputs against the supplied archive. [Release checksums](https://github.com/Abdulhamid-99/text-vs-numerical-communication/releases/download/v2/SHA256SUMS.txt) cover the public copies.

## S1 through S3

From the repository root, run the following command with Python and NumPy installed. The checks were run with Python 3.13.5 and NumPy 2.3.5.

```sh
python evidence/verify.py
```

The command checks the SHA-256 digest of each of the original three ZIPs, extracts it to a fresh temporary directory and runs the checker included in the supplement. It exits with an error if a file is missing, a digest differs or a checker fails. It can run offline on a CPU.

| Supplement | What the command verifies |
| --- | --- |
| S1 | Recomputes the 16 prespecified paired comparisons from their counts, including exact McNemar tests and the global Holm correction. Six corrected comparisons favor text. |
| S2 | Checks the saved budget sweep (180 rows), family-level PCA diagnostics (256 rows) and packet-cost arithmetic. The intervals and fidelity measurements are stored results. |
| S3 | Verifies 123 file hashes and recomputes mean retrieval scores for 103 conditions using the saved per-query metrics from ArguAna, BRIGHT Biology and SciFact. |

These checks use saved experimental outputs. Model inference, decoding transmitted packets, and retrieving and ranking documents require the experiment or replay commands elsewhere in this repository. Each ZIP includes a README describing its inputs and scope.
