# Policy claim checker — v2

Version 2 keeps version 1 available and adds indexed retrieval plus a local
natural language inference (NLI) classifier.

## Request flow

1. Split a policy into passages of up to about 120 words, retaining Markdown
   headings and PDF page numbers.
2. Build an in-memory inverted BM25 index when a new policy is uploaded. The
   Streamlit session reuses that index for the same file.
3. Retrieve the five best passages for each answer claim and batch those pairs
   through `cross-encoder/nli-MiniLM2-L6-H768`.
4. Show supported, contradicted, unsupported, needs-review, or not-found results
   with the source passages and diagnostic tags.

The model can add `NUMBER_MISMATCH`, `UNIT_MISMATCH`, `DATE_MISMATCH`, and
`NEGATION_MISMATCH` tags. For a clear, single quantity conflict, it displays a
possible correction copied from the policy passage. It does not generate
replacement text for ambiguous claims.

The NLI confidence thresholds are initial defaults, not calibrated probabilities.
Calibrate them with representative policy claims before relying on the labels.
The model weights download on the first check and are reused by later checks.

## Model

`cross-encoder/nli-MiniLM2-L6-H768` is a pretrained three-way NLI classifier.
The application uses the policy passage as the premise and the answer claim as
the hypothesis. It runs on the available PyTorch device and batches the retrieved
passages rather than scoring the complete policy against each claim.
