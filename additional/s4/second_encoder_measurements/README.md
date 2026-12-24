# Supplementary measurements for a second retrieval encoder

This package accompanies the second-encoder comparison under a 64-byte message ceiling. The 1,392 rows represent held-out queries from modified ArguAna (989), BRIGHT Biology (103) and SciFact (300). The text channel uses the previously selected extractive token-message method with hybrid BM25 and dense ranking. The numerical channel uses one sign per selected embedding coordinate. The primary second-encoder representation has 256 dimensions and occupies 40 bytes. The 384-coordinate sensitivity occupies 56 bytes, matching the size of the original BGE numerical packet. The 8-byte headers are included in both lengths.

## Recompute the reported values

Extract the ZIP into a new directory. The offline check uses Python and NumPy. It recomputes the means, the paired differences and the six descriptive cluster-bootstrap intervals using 20,000 resamples.

```shell
python -m pip install numpy==2.3.5
python check_measurements.py
```

`measurements.csv` contains the study identifier for each dataset, anonymized row/component codes, the complete message lengths and the paired query-level NDCG@10 values for both encoders. The second-encoder pairs compare sign with text at matching encoder dimensions. Original BGE scores at 384 dimensions are paired by original query ID before anonymization. The checker also subtracts the original BGE sign-minus-text contrast from the static encoder's 384-dimensional contrast for each query, then resamples entire dependency components. This post hoc comparison estimates a change in the end-to-end channel contrast. All four arms use the original 64-byte ceiling and both sign channels use 56 bytes.

`summary.json` gives aggregate results and the measurement-file digest. `protocol.json` records the settings chosen before the secondary model run. The original BGE outcomes on these same benchmark queries were already known. The original comparison and per-query data can be checked using the published [ArguAna replay](https://github.com/Abdulhamid-99/text-vs-numerical-communication/tree/67d48b831f5488c86ae36a8fc97a7939dbc5fe73/retrieval/replay), [transfer experiment](https://github.com/Abdulhamid-99/text-vs-numerical-communication/tree/67d48b831f5488c86ae36a8fc97a7939dbc5fe73/retrieval/transfer) and [Supplement S3](https://github.com/Abdulhamid-99/text-vs-numerical-communication/tree/67d48b831f5488c86ae36a8fc97a7939dbc5fe73/evidence).

## Regenerate packets and rankings from source

Use the original study's pinned [public code revision](https://github.com/Abdulhamid-99/text-vs-numerical-communication/tree/67d48b831f5488c86ae36a8fc97a7939dbc5fe73), a fresh output directory and an external input cache. The script can download the inputs and weights. It verifies cached files by hash and needs no historical packets, rankings, labels from the submitted supplement, or saved corpus embeddings. Official benchmark relevance judgments enter only the evaluation.

```shell
git clone https://github.com/Abdulhamid-99/text-vs-numerical-communication.git
git -C text-vs-numerical-communication checkout --detach 67d48b831f5488c86ae36a8fc97a7939dbc5fe73
python -m pip install -r requirements.txt
python rerun_public.py --repository text-vs-numerical-communication --cache source-cache --output new-run
```

When the ArguAna ZIP is available, put the [original archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/arguana.zip) in `source-cache/arguana.zip`. Otherwise the public loader uses the hash-pinned BEIR mirror. The [BRIGHT Biology](https://huggingface.co/datasets/xlangai/BRIGHT/tree/3066d29c9651a576c8aba4832d249807b181ecae) query and corpus parquets are accepted under `biology-examples.parquet` and `biology-documents.parquet`. For SciFact, use the [official BEIR archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) as `scifact.zip`, or allow the loader to retrieve its pinned public corpus, queries and judgments. The exact links and source digests are in the public code revision's `retrieval/protocol.json` and `retrieval/transfer/benchmarks.py`.

The [Sentence Transformers retrieval checkpoint](https://huggingface.co/sentence-transformers/static-retrieval-mrl-en-v1/tree/f60985c706f192d45d218078e49e5a8b6f15283a) was [first uploaded in October 2024](https://huggingface.co/sentence-transformers/static-retrieval-mrl-en-v1/commit/b8dc4b220a5ce3a15bf1b9dc01b12c2f57eec287). The tested [snapshot](https://huggingface.co/sentence-transformers/static-retrieval-mrl-en-v1/commit/f60985c706f192d45d218078e49e5a8b6f15283a) is dated 17 January 2025. The [model card](https://huggingface.co/sentence-transformers/static-retrieval-mrl-en-v1/blob/f60985c706f192d45d218078e49e5a8b6f15283a/README.md) describes 256 as a trained Matryoshka output dimension. The 384-coordinate prefix is intermediate between two training targets. The original [BGE snapshot](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a) supplies the wire tokenizer, not the new scoring model. A fresh rerun re-encodes all 69,918 document entries, along with all sender and decoded text queries, given the pinned model on CPU.

`frozen_digests.json` commits to each ordered set of delivered text packets, numerical packets, query IDs and top-ten document lists for comparison. Each SHA-256 digest processes items in original evaluation order. An item has an eight-byte big-endian length prefix followed by its bytes. A ranking item is the compact ASCII JSON serialization of the original query ID and ordered document IDs. The full replay checks the sequence of each query and every individual item by the ordered-bank digests and fails on any difference. The hashes permit checking public inputs without shipping recoverable benchmark packets or rankings. Hardware and numerical-library differences may affect rank ties. A discrepancy is reported, not treated as a matching score.

`public_rerun_verified.json` records a second CPU execution over all three original source datasets. All 4,176 delivered packets and all 5,568 ordered top-ten document lists matched the first execution, after rebuilding the ArguAna split and IDF, encoding the query and document texts again, and rebuilding the lexical index. Both the historical and source-only runs use the same public ranking algorithms. A separate verifier scored the recorded rankings against the original judgments and independently regenerated the sign payloads.
