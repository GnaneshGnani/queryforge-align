# QueryForge Manual Review

Manual review source: `qualitative_examples.jsonl`.

## Summary

The saved examples contain `20` SIMPO regressions. All are from
`concert_singer`, so they are not a broad sample of Spider; they are a focused
slice showing the failure mode early in validation.

Error buckets in the saved examples:

- `18` syntax errors.
- `1` non-SQL-text output.
- `1` schema hallucination.

## Hand-Labeled Failure Patterns

| pattern | evidence | read |
| --- | --- | --- |
| Natural language before SQL | `spider-validation-00000000` | SIMPO emits explanatory prose before the query, so SQLite fails before reaching the SQL. |
| Token repetition/collapse | `spider-validation-00000001` | The output repeats malformed join fragments and is not recoverable with simple SQL extraction. |
| Formatting breaks identifiers | `spider-validation-00000002` | Markdown fencing plus missing spaces creates `SELECTName`-style invalid SQL. |
| Unicode/noise suffix | `spider-validation-00000003` | The output contains non-SQL text appended to an otherwise simple query. |
| Schema hallucination | `spider-validation-00000007` | SIMPO invents `_song_release_year`, which does not exist in the schema. |

## Decision

Do not run QueryForge DPO from the current preference data yet. The completed
SIMPO run shows that the preference objective can damage the SQL output format.
Before another post-training pass, audit the preference pairs for SQL-only
format, schema-valid identifiers, and execution-equivalent but malformed
answers.

The valid portfolio claim is SFT plus executable evaluation, with SIMPO framed
as a negative post-training ablation.
