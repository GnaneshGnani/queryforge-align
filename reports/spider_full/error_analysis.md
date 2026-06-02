# QueryForge Error Analysis

| bucket | base | sft | simpo |
| --- | --- | --- | --- |
| correct | 778 | 788 | 48 |
| non_sql_text | 0 | 0 | 187 |
| runtime_error | 3 | 2 | 29 |
| schema_hallucination | 44 | 42 | 66 |
| syntax_error | 0 | 0 | 665 |
| valid_wrong_result | 209 | 202 | 39 |

## Complexity Buckets

| gold SQL bucket | base | sft | simpo |
| --- | --- | --- | --- |
| aggregation | 87.56% | 90.05% | 6.47% |
| filter | 83.65% | 80.50% | 7.55% |
| grouping | 67.50% | 73.33% | 0.00% |
| join | 65.69% | 66.42% | 0.00% |
| ordering | 80.81% | 83.84% | 11.11% |
| simple | 85.11% | 78.72% | 25.53% |

## Read

- SFT is the only usable post-training checkpoint from these runs.
- SIMPO collapse is primarily a validity/format collapse, not a subtle execution-result regression.
- Saved SFT-vs-SIMPO regression examples to `qualitative_examples.jsonl`.
