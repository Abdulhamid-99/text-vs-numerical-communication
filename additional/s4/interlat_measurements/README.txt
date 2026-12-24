Interlat transfer and the C2C interface check

This package contains observed small-model results and all recorded application
packets needed to recompute the measurements. It does not distribute weights.

The practical starting points are experiments/interlat/qa_heldout/summary.json
and oracle_summary.json in the same directory, episode_measurements.csv (128
original/alternate world rows; 64 independent families), and COMPARISON_NOTES.txt.
The C2C result in c2c_smoke/result.json is a component-level check and has
no QA score. qa_plan.json and oracle_plan.json distinguish the primary
exploratory comparison from the added oracle diagnostic.

Once extracted, run from the top of the bundle:
    python experiments/interlat/validate_comparison.py
This offline check needs only Python and no model weights. The file
SHA256SUMS.json gives member digests of the unmodified archive.

Full inference reproduction requires pinned model downloads and the official
Interlat source. See experiments/interlat/COMPARISON_NOTES.txt for commands.
Synthetic held-out inputs and the frozen QA scoring and prompt code are taken
from the accompanying study repository, checked against revision 67d48b8.
The shared reference is https://github.com/Abdulhamid-99/text-vs-numerical-communication/tree/67d48b831f5488c86ae36a8fc97a7939dbc5fe73 .
