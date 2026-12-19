# SourceMind benchmark report

_Generated 2026-12-19 06:58 UTC by `python -m eval.report`. Do not edit by hand._

Numbers in parentheses are 95% bootstrap confidence intervals. With small question counts the intervals are wide, so small differences are noise. Per-category numbers are descriptive only.

## Arms

| Arm | Dataset | Questions | Models (main / fast) | Judge | Code |
|---|---|---|---|---|---|
| `v2_crag_groq` | `eval\datasets\pilot.jsonl` (sha256 `efd4faddab`) | 43 | openai/gpt-oss-120b / openai/gpt-oss-20b | deepseek-flash | `6fba040 (dirty)` |
| `v2_pilot_groq` | `eval\datasets\pilot.jsonl` (sha256 `efd4faddab`) | 43 | openai/gpt-oss-120b / openai/gpt-oss-20b | deepseek-flash | `6fba040 (dirty)` |

## Headline metrics

| Metric | `v2_crag_groq` | `v2_pilot_groq` |
|---|---|---|
| Retrieval hit@5 | 76% (61–91) | 76% (61–91) |
| MRR | 0.61 (0.48–0.74) | 0.61 (0.48–0.74) |
| Evidence recall@5 | 68% | 68% |
| Answer correct | 79% (64–91) | 76% (61–91) |
| Correct refusals (unanswerable) | 90% (70–100) | 90% (70–100) |
| False refusals (answerable) | 12% | 9% |
| Inline citation precision | 74% | 72% |
| Inline citation recall | 68% | 68% |
| Shown citation-card precision | 26% | 26% |
| Latency p50 (s) | 15.20 | 14.49 |
| Latency p95 (s) | 33.33 | 35.30 |

## `v2_crag_groq`: by category

| Category | n | hit@5 | Answer correct | Refusal (correct / false) | p50 latency |
|---|---|---|---|---|---|
| comparative | 5 | 100% | 80% | 0% | 29.47 |
| exact_id | 5 | 80% | 100% | 0% | 14.25 |
| factoid | 10 | 80% | 90% | 10% | 4.48 |
| follow_up | 4 | 75% | 50% | 25% | 20.75 |
| multi_hop | 4 | 75% | 75% | 25% | 21.38 |
| paraphrase | 5 | 40% | 60% | 20% | 16.88 |
| unanswerable | 10 | — | — | 90% | 14.35 |

Failure attribution (wrong answers only): **generation** 5, **citation** 3, **retrieval** 2, **hallucination** 1

- *retrieval*: no gold page/window reached the LLM
- *generation*: gold evidence was retrieved but the answer was wrong or a false refusal
- *citation*: answer correct but its inline citations miss the gold page
- *hallucination*: answered a question whose answer is not in the source

## `v2_pilot_groq`: by category

| Category | n | hit@5 | Answer correct | Refusal (correct / false) | p50 latency |
|---|---|---|---|---|---|
| comparative | 5 | 100% | 80% | 0% | 28.45 |
| exact_id | 5 | 80% | 100% | 0% | 14.44 |
| factoid | 10 | 80% | 90% | 10% | 14.04 |
| follow_up | 4 | 75% | 50% | 0% | 20.52 |
| multi_hop | 4 | 75% | 75% | 25% | 18.53 |
| paraphrase | 5 | 40% | 40% | 20% | 12.61 |
| unanswerable | 10 | — | — | 90% | 11.82 |

Failure attribution (wrong answers only): **generation** 5, **retrieval** 3, **citation** 2, **hallucination** 1

- *retrieval*: no gold page/window reached the LLM
- *generation*: gold evidence was retrieved but the answer was wrong or a false refusal
- *citation*: answer correct but its inline citations miss the gold page
- *hallucination*: answered a question whose answer is not in the source

