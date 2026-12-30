# Citation Guard Evaluation

`smoke_cases.jsonl` is a small deterministic-style smoke set for checking whether the
claim-level citation guard distinguishes supported claims from partial support, wrong
numbers, missing citations and incorrect citation IDs.

It is **not** the final RAG benchmark. For resume metrics, export real answers and the
evidence shown to the answer model from SuperMew runs, then label each case with
`expected_violation`. Optional `required_answer_terms` and `forbidden_answer_terms`
check that an enforced repair actually removed the bad detail and kept the grounded
one. Keep a development split for prompt tuning and report only on a held-out split.

```bash
PYTHONPATH=. .venv/bin/python scripts/evaluate_citation_guard.py \
  --dataset evals/citation_guard/smoke_cases.jsonl \
  --mode audit \
  --report /tmp/citation-guard-smoke.json
```

The report contains only case IDs, verdict counts, status, latency and error codes. It
does not persist answers, claims, reasons or evidence text.
