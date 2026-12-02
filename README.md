# Policy claim checker

A small Python CLI that checks each sentence in an AI answer against a policy
document. It uses word overlap, then checks that numbers, common time/currency
units, and negation agree.
It has no third-party dependencies or API calls.

## Run it

From this directory:

    python3 checker.py --reference path/to/policy.txt --answer path/to/answer.txt

Add --json for machine-readable output. Each verdict includes the answer
claim, the closest policy sentence, a word-coverage score, and a short reason.

To see the three built-in examples:

    python3 run_examples.py

To run the tests:

    python3 -m unittest discover -s tests -v

## Verdicts

- supported: high word coverage, with matching claim numbers and negation.
- uncertain: some overlap, but the match is weak or a number/negation check failed.
- not_found: too little word overlap for this checker to find support.

The score is a simple word-coverage ratio, not a probability. not_found means
the policy did not provide enough matching wording; it does not prove the claim
is false.

## Limitations and next change

This approach can miss paraphrases that use different words, and it can mistake
shared vocabulary for support. The negation check only notices whether a
sentence contains a negation word; it does not understand which phrase that
word applies to. For a next version, I would replace the overlap heuristic with
a local entailment model and keep the policy sentence as visible evidence.
