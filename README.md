# Tiny SQL Expert (SLM Optimization Challenge)

This project demonstrates how to prompt a sub‑4B parameter model to translate English questions into SQL with a validation-driven self-correction loop.

## Stack
- **Model**: `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (≈1.1B params)
- **Runtime**: Python 3.13 + `transformers`, `torch`, `sqlglot`, `rich`
- **DB**: In-memory SQLite seeded with a small retail schema

## Schema
```
users(user_id PK, full_name, city, loyalty_tier)
orders(order_id PK, user_id FK->users, product_id FK->products, quantity, order_date, status)
products(product_id PK, product_name, category, price)
```

The JOIN graph requires `orders.user_id -> users.user_id` and `orders.product_id -> products.product_id`. Aggregations and filters across tables are supported.

## Prompting Strategy
- **Few-shot + instructions**: Two representative JOIN-heavy exemplars ensure structure fidelity.
- **Chain-of-constraint** (lightweight CoT): Guidelines enumerate column/table restrictions, destructive command bans, and formatting rules. Feedback from the validation loop is appended to the prompt as natural language, giving the model context on what failed previously.
- **Output contract**: The system prompt enforces “SQL only” responses. A post-processor trims any stray formatting.

## Self-Correction Loop
For every query:
1. Generate SQL from the small model.
2. Validate for forbidden keywords and parse with `sqlglot`.
3. Execute against SQLite to catch schema/column errors.
4. If validation/execution fails, feed the error text back into the next prompt and retry (max retries configurable).

Run the demo to see a forced first-failure and successful retry:

```bash
pip install -r requirements.txt
python tiny_sql_expert.py --demo
```

Logs (stderr) show the failure plus retry, while stdout prints only the final SQL.

## Translating Custom Questions

```bash
python tiny_sql_expert.py -q "Which Bengaluru customers bought kitchen products in July 2024?"
```

The final stdout line is the raw SQL query satisfying the problem constraint.

## Notes
- The project keeps everything local—no calls to GPT-4 or other large models.
- `sqlglot` ensures SQL syntax correctness, while SQLite execution confirms schema alignment.
- You can extend `SEED_ROWS` or add more few-shot exemplars to specialize for new domains.


