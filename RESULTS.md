# Benchmark Results and Reflection

The following results were produced with:

```powershell
python src\benchmark.py --offline
```

## Standard benchmark

| Agent | Agent tokens | Prompt tokens | Recall | Quality | Memory | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 1,031 | 11,746 | 0% | 50.0% | 0 bytes | 0 |
| Advanced | 1,067 | 17,791 | 100% | 49.3% | 2,408 bytes | 0 |

The baseline forgets facts when recall is tested in a new thread. The advanced
agent reads the persistent user profile and therefore retains the corrected
name, location, profession, preferences, food, drink, and pet facts.

On short and medium conversations, advanced memory is not free. Injecting the
profile adds prompt context, so its prompt-token cost is higher than the
baseline before compaction becomes useful.

## Long-context stress benchmark

| Agent | Agent tokens | Prompt tokens | Recall | Quality | Memory | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 214 | 21,630 | 0% | 50.0% | 0 bytes | 0 |
| Advanced | 321 | 10,229 | 100% | 70.0% | 2,073 bytes | 3 |

The baseline repeatedly processes its complete thread history. The advanced
agent keeps recent messages and a bounded summary, cutting estimated prompt
processing by about 52.7% while retaining cross-session facts.

Compact memory primarily improves prompt context cost, not generated response
tokens. It also creates risks: summaries can omit nuance, extraction can store
an incorrect fact, and persistent files grow over time.

## Guardrails and bonus work

- Structured extraction stores one canonical value for each profile field.
- Confidence scoring blocks uncertain facts below a configurable threshold.
- New corrections replace old values and preserve bounded conflict history.
- Metadata records confidence, update time, and a shortened source excerpt.
- Memory decay excludes stale facts from prompts without destroying audit data.
- Recall questions are not treated as new profile facts.
- Compact summaries are bounded so summary growth does not recreate the
  original context-growth problem.
- Tests cover profile editing, compaction, cross-session recall, prompt
  reduction, confidence filtering, decay, correction history, question safety,
  and bounded summaries.

The remaining production limitation is that extraction and confidence scoring
are rule-based. A real system should add calibrated model confidence,
user-visible memory controls, encryption, and a stronger policy for sensitive
facts. The sidecar metadata increases storage cost, but makes corrections and
decay explainable instead of silently deleting history.

Compared with storing markdown alone, provenance metadata increases the
standard benchmark footprint to 2,408 bytes and stress footprint to 2,073
bytes. This is the explicit complexity/storage trade-off paid for auditable
confidence, correction history, and decay.
