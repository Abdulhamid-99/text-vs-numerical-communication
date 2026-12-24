Precision-matched and adaptive PCA state experiments, review round 1

qwen/ and llama/ each contain family-level scores, actual on-wire packet sizes,
packet fingerprints, two aggregate summaries and the paired contrasts. Each
record is a held-out family under one model. Each model has 64 QA and 64
navigation families. The two models reuse the same families. The data contain
synthetic task outcomes and no personal information.

Extract the ZIP, install numpy and scipy, and run:

    python verify_state.py

The offline verifier checks member hashes, byte/bit conversion, budget
admission, delivery fallback, adaptive-packet reuse, and all published
aggregate and paired statistics. The reference run used Python 3.13,
NumPy 2.3.5 and SciPy 1.18.1. Running the verifier requires no model
checkpoints or accelerator. It reproduces the analysis of recorded scores.

Field definitions

cap is in bits. int4 and int8 identify PCA coefficients. Model weights
were int8 in both configurations. *_bytes is the serialized application
packet length, inclusive of all framing, shape and quantization scales.
*_bits is eight times this length. *_high is task success with assured
delivery. *_admitted indicates whether the complete packet fits under
the original Low cap. *_low is the observed delivered-message success
when admitted and the paired no-message success otherwise.

adaptive_rank is the largest prefix of the original PCA components that
fits the original Low cap while retaining all source positions.
adaptive_source is "new" for newly decoded packets or "recorded_pca" for
an unchanged packet with the same original prediction. text_success is
common to High and Low because every text packet is admitted. no_message
is the recorded result when the receiver gets no packet. The QA outcome
is correct extracted answer; navigation uses executed route success.

study_design.json defines the post-review estimands. The test unit is
the paired family. Exact tests and 95% paired intervals in this package
are exploratory and pointwise; they are outside the original 16
prespecified comparisons. Paired confidence intervals and family-resampled
bootstrap diagnostics are both retained, including degenerate replicates.
The conservative intervals are preferable to treating a zero-width
bootstrap interval as evidence of equality.

paired_analysis.py is the study's own previously released statistics
implementation. The associated project, pinned models and original
state-transfer runtime are documented at:
https://github.com/Abdulhamid-99/text-vs-numerical-communication

The package contains measurements, scoring inputs and analysis code. The
original checkpoint licenses apply to their respective models, which are
obtained separately. NumPy and SciPy are external dependencies.
