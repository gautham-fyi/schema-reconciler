# schema-reconciler

**Map unknown schemas and messy data onto a canonical model, using deterministic rules first and a constrained decision model only where the rules aren't sure.**

[![CI](https://github.com/gautham-fyi/schema-reconciler/actions/workflows/ci.yml/badge.svg)](https://github.com/gautham-fyi/schema-reconciler/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Give `schema-reconciler` a CSV, JSON file, spreadsheet or database table it has never seen, plus the schema you want, and it returns:

1. a reviewable **mapping plan** (YAML) saying which source column becomes which field and how its values are normalised, and
2. clean canonical rows, with a **rejects** file for values that couldn't be normalised.

The repository also contains a **benchmark** comparing a decision model ([JEV 1.13](https://openrouter.ai/typesafe/jev-1.13)) with frontier chat LLMs on real-world schema matching, measuring accuracy, latency, cost, repeatability and calibration.

---

## Results

Column mapping on **T2Dv2**, a hand-annotated gold standard of 217 real web tables (1,081 columns, 36 entity types). Each model chooses a field, or "unmapped", for every column without help from the rules.

| Method | Accuracy (95% CI) | Median latency | Cost / 1k columns | Same answer on repeat |
|---|---:|---:|---:|---:|
| Rules only | 55.0% (51.8–58.2) | 7 ms | $0 | 100% |
| **JEV 1.13** (decision model) | **91.6%** (89.6–93.4) | **175 ms** | **$0.027** | **99.5%** |
| GPT-5.6 Luna | 90.7% (88.7–92.7) | 1.99 s | $0.101 | 96.9% |
| Gemini 3.8 Flash | 93.1% (91.5–94.5) | 3.50 s | $0.417 | 99.0% |
| Claude Sonnet 5.5 | 92.9% (91.3–94.5) | 2.97 s | $1.804 | 98.7% |

- **JEV is statistically tied with all three LLMs** on accuracy: exact McNemar with Holm correction gives p ≥ 0.26 for each pair. It is **11–20× faster** and **4–68× cheaper**.
- **Rules alone fail on real headers.** They get 16% of the columns whose header shares no words with the field name, against 89–91% for every model.
- **Synthetic data misleads.** On a generated dataset all models scored 97–99.6% and GPT-5.6 Luna ranked first. On real tables it ranked last of the four.

Full reports:
- [`results/report.html`](results/report.html): paper-style report with figures, one tab for real data and one for synthetic. Download it and open it in a browser.
- [`results/real-t2dv2/report.md`](results/real-t2dv2/report.md) and [`results/synthetic/report.md`](results/synthetic/report.md): the same content as Markdown.

---

## How it works

```mermaid
flowchart LR
    S[(Unknown source<br/>CSV · JSON · XLSX · SQL)] --> P[Profile columns<br/>types · patterns · samples]
    P --> R{Rule score<br/>≥ 0.85 and<br/>lead ≥ 0.10?}
    R -- yes --> M[Mapping plan<br/>YAML, reviewable]
    R -- no --> D[Decision model<br/>pick one of top-k fields<br/>or unmapped]
    D --> M
    M --> A[Apply plan<br/>code only, no model]
    A --> O[(Canonical rows)]
    A --> X[(Rejects)]
```

The model is used only to **classify into a closed set**. It never generates free text and never touches cell values.

| Stage | Decided by | Deterministic |
|---|---|---|
| Profile columns (type, null rate, value patterns, samples) | code | yes |
| Score column → field (name tokens, abbreviations, aliases, value patterns) | code | yes |
| Accept clear matches | code | yes |
| Ambiguous columns: choose one of the top-k fields or `__unmapped__` | model | pinned and locked |
| Enum labels (`"Cancelled"` → `churned`) | aliases first, then the model over allowed values | pinned and locked |
| Date order (dd/mm vs mm/dd) and decimal separator | code, once per column | yes |
| Value normalisation (email, E.164 phone, ISO date, number, bool, enum) | code | yes |
| Apply plan to data | code only | yes |

**Pinning.** Decision models (`typesafe/jev-*`) go through OpenRouter's Decisions API as typed `choice` questions, which return a probability for each option. Chat models get a strict JSON schema whose `enum` lists only the allowed answers. `temperature`, `top_p` and `seed` are sent only where the model supports them, so `require_parameters` routing never fails. Every answer is validated in code: invalid or low-confidence answers go to `needs_review`, and one-to-one conflicts are resolved in a fixed order.

**Locking.** Hosted models are not bit-exact even at temperature 0, so every response is stored in a content-addressed lock cache (`.reconciler_lock/`, keyed by the SHA-256 of the full request). The same request always gets the same stored answer. With `RECONCILER_OFFLINE=1`, a request that isn't in the cache fails instead of calling the network, which suits CI.

---

## Quick start

```bash
uv sync
cp .env.example .env          # add OPENROUTER_API_KEY
```

```bash
uv run schema-reconciler profile examples/crm_export.csv
uv run schema-reconciler plan examples/shop_users.json --schema examples/customer.schema.yaml --out plans/shop.yaml
uv run schema-reconciler apply examples/shop_users.json --plan plans/shop.yaml --schema examples/customer.schema.yaml \
    --out out/shop.csv --rejects out/shop.rejects.csv
```

Review or edit the plan before applying it: change a `target_field`, fix a `value_map`, or accept a `suggestion`. Applying never calls a model.

Reconcile several sources into one table (plans are reused once written):

```bash
uv run schema-reconciler run examples/crm_export.csv examples/shop_users.json --schema examples/customer.schema.yaml --out-dir out
```

Databases work with any SQLAlchemy URL plus `--table` or `--query` (`uv sync --extra postgres` for Postgres):

```bash
uv run schema-reconciler plan "postgresql+psycopg://user@host/db" --table legacy_customers --schema examples/customer.schema.yaml
```

### Canonical schema

```yaml
entity: customer
fields:
  - name: status
    type: enum            # string | email | phone | date | datetime | number | integer | boolean | enum
    description: Lifecycle status of the account.
    aliases: [state, account status]
    values: [active, trial, churned]
    value_aliases: {churned: [cancelled, closed]}
  - name: phone
    type: phone
    params: {default_country_code: "1"}
```

Good `description`s and `aliases` are the cheapest way to raise rule-only accuracy and reduce model calls.

### Safety rails

- `apply` refuses to run if the schema changed since the plan was built, or if a mapped source column has disappeared. New, unplanned columns are reported.
- `RECONCILER_SEND_SAMPLES=0` sends only column names and statistics to the model, never cell values.
- Database passwords are stripped from the source label written into plans.

---

## Reproducing the benchmark

```bash
./scripts/fetch_t2dv2.sh      # 2.6 MB, checksum-verified

uv run schema-reconciler bench --dataset t2d --tasks columns --repeats 3 --budget 5 \
    -m typesafe/jev-1.13 -m openai/gpt-5.6-luna -m google/gemini-3.8-flash -m anthropic/claude-sonnet-5.5
```

```bash
uv run schema-reconciler bench --simulate      # whole harness against a built-in simulator: no key, no cost
```

To re-render reports from saved results without calling any model:

```bash
uv run schema-reconciler bench-report results/real-t2dv2/results.json results/synthetic/results.json --out results/report.html
```

**Protocol.**
- **Tasks:** model-only column mapping, model-only label normalisation, and the full rules-first pipeline. The real-data run uses column mapping only, to stay within budget.
- **Prompts:** every model sees every schema field in schema order, with no rule hints.
- **Repeats:** repeat passes bypass the cache. All jobs from all models run interleaved in one seeded shuffled order, so time-of-day effects are shared.
- **Budget:** before the run, a dry-run estimator builds and prices the real request payloads (within about 2% of the actual bill). During the run, a hard cap with an in-flight reserve skips repeat passes before it would exceed the budget.

**Statistics.**
- Table-clustered bootstrap confidence intervals.
- Wilson intervals.
- Exact McNemar tests with Holm correction.
- Expected calibration error and Brier score.
- Latency percentiles with bootstrap confidence intervals.

**Data.** [T2Dv2](http://webdatacommons.org/webtables/goldstandardV2.html) (Web Data Commons, correspondences Apache 2.0). One canonical schema per DBpedia class is derived from the annotated properties. Field types are inferred from the data and no aliases are given, so no header text leaks into the schema.

---

## Project layout

```
src/schema_reconciler/
  profile.py  matchers.py      column profiling and rule scoring
  resolvers.py  llm.py         decision-model and chat-model resolvers, lock cache
  reconcile.py  apply.py       plan building, conflict resolution, plan application
  transforms.py                deterministic value normalisers
  bench/                       datasets, runner, budget guard, estimator, statistics, report
results/                       published benchmark results and reports
scripts/fetch_t2dv2.sh         dataset download
tests/                         pytest suite (runs offline)
```

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## License

MIT. See [LICENSE](LICENSE).
