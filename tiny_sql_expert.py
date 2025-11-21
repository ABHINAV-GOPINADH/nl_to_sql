import argparse
import re
import sqlite3
from dataclasses import dataclass
from typing import List, Optional, Tuple

import sqlglot
import torch
from rich.console import Console
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
FORBIDDEN_KEYWORDS = ("drop", "delete", "truncate", "alter")


SCHEMA_DDL = """
CREATE TABLE users (
    user_id INTEGER PRIMARY KEY,
    full_name TEXT NOT NULL,
    city TEXT NOT NULL,
    loyalty_tier TEXT NOT NULL
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    product_name TEXT NOT NULL,
    category TEXT NOT NULL,
    price REAL NOT NULL
);

CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    quantity INTEGER NOT NULL,
    order_date TEXT NOT NULL,
    status TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (user_id),
    FOREIGN KEY (product_id) REFERENCES products (product_id)
);
"""


SEED_ROWS = {
    "users": [
        (1, "Asha Nair", "Bengaluru", "GOLD"),
        (2, "Kabir Khan", "Mumbai", "SILVER"),
        (3, "Meera Joshi", "Pune", "BRONZE"),
        (4, "Rohit Patel", "Delhi", "GOLD"),
    ],
    "products": [
        (1, "Noise Cancelling Headphones", "Electronics", 199.0),
        (2, "Smartphone Gimbal", "Electronics", 129.0),
        (3, "Travel Backpack", "Outdoors", 89.0),
        (4, "Cold Brew Maker", "Kitchen", 49.0),
    ],
    "orders": [
        (1, 1, 1, 1, "2024-05-12", "SHIPPED"),
        (2, 1, 2, 2, "2024-06-02", "SHIPPED"),
        (3, 2, 3, 1, "2024-06-18", "PENDING"),
        (4, 3, 4, 3, "2024-07-01", "DELIVERED"),
        (5, 4, 1, 1, "2024-07-10", "CANCELLED"),
        (6, 2, 2, 1, "2024-08-05", "DELIVERED"),
    ],
}


SCHEMA_SUMMARY = """Schema:
- users(user_id PK, full_name, city, loyalty_tier)
- orders(order_id PK, user_id FK->users, product_id FK->products, quantity, order_date, status)
- products(product_id PK, product_name, category, price)

Key relationships:
- orders.user_id joins users.user_id
- orders.product_id joins products.product_id
"""


FEW_SHOT_EXAMPLES = [
    (
        "List each loyalty tier with the total number of orders placed.",
        "SELECT u.loyalty_tier, COUNT(o.order_id) AS total_orders "
        "FROM users u JOIN orders o ON u.user_id = o.user_id "
        "GROUP BY u.loyalty_tier ORDER BY total_orders DESC;"
    ),
    (
        "Show the product name and buyer name for delivered orders.",
        "SELECT o.order_id, u.full_name, p.product_name "
        "FROM orders o JOIN users u ON o.user_id = u.user_id "
        "JOIN products p ON o.product_id = p.product_id "
        "WHERE o.status = 'DELIVERED';"
    ),
]


@dataclass
class GenerationResult:
    sql: str
    error: Optional[str] = None


class TinySQLExpert:
    def __init__(self) -> None:
        self.console = Console(stderr=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.console.log(f"Loading model {MODEL_ID} on {self.device}…")
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.model.eval()

        self.console.log("Setting up in-memory SQLite schema…")
        self.conn = sqlite3.connect(":memory:")
        self._bootstrap_schema()

    def _bootstrap_schema(self) -> None:
        cursor = self.conn.cursor()
        cursor.executescript(SCHEMA_DDL)
        cursor.executemany(
            "INSERT INTO users (user_id, full_name, city, loyalty_tier) VALUES (?, ?, ?, ?);",
            SEED_ROWS["users"],
        )
        cursor.executemany(
            "INSERT INTO products (product_id, product_name, category, price) VALUES (?, ?, ?, ?);",
            SEED_ROWS["products"],
        )
        cursor.executemany(
            "INSERT INTO orders (order_id, user_id, product_id, quantity, order_date, status) "
            "VALUES (?, ?, ?, ?, ?, ?);",
            SEED_ROWS["orders"],
        )
        self.conn.commit()

    def _build_prompt(self, question: str, feedback: Optional[str]) -> str:
        examples_str = "\n".join(
            f"Q: {q}\nSQL: {sql}"
            for q, sql in FEW_SHOT_EXAMPLES
        )
        feedback_block = (
            f"\nPrevious SQL failed validation: {feedback}\n"
            "Return ONLY a corrected SQL query that satisfies the schema."
            if feedback
            else ""
        )
        user_content = (
            "You translate natural language into SQL for the following schema.\n"
            f"{SCHEMA_SUMMARY}\n"
            "Guidelines:\n"
            "- Always use explicit JOINs based on the schema relationships.\n"
            "- Never invent tables or columns.\n"
            "- Output only a single SQL SELECT statement terminated by a semicolon.\n"
            "- Avoid destructive statements like DROP/DELETE.\n\n"
            "Examples:\n"
            f"{examples_str}\n\n"
            f"User question: {question}\n"
            "Return only the SQL.\n"
            f"{feedback_block}"
        )
        messages = [
            {"role": "system", "content": "You are a careful SQL planner for a retail analytics team."},
            {"role": "user", "content": user_content},
        ]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def _call_model(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.2,
                do_sample=False,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        completion = self.tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[-1]:],
            skip_special_tokens=True,
        )
        return completion.strip()

    def _extract_sql(self, raw_completion: str) -> str:
        cleaned = raw_completion.strip().strip("`")
        cleaned = re.sub(r"```sql|```", "", cleaned, flags=re.IGNORECASE)
        sql_match = re.search(r"(select.+)", cleaned, re.IGNORECASE | re.DOTALL)
        if not sql_match:
            return cleaned
        sql = sql_match.group(1).strip()
        if not sql.endswith(";"):
            sql += ";"
        return sql

    def _validate_sql(self, sql: str) -> Tuple[bool, Optional[str]]:
        lowered = sql.lower()
        if any(keyword in lowered for keyword in FORBIDDEN_KEYWORDS):
            return False, "Forbidden keyword detected."
        try:
            sqlglot.parse_one(sql, read="sqlite")
        except sqlglot.errors.ParseError as exc:
            return False, f"SQL parsing error: {exc}"
        return True, None

    def _execute_sql(self, sql: str) -> Tuple[bool, Optional[str]]:
        cursor = self.conn.cursor()
        try:
            cursor.execute(sql)
            cursor.fetchall()
            return True, None
        except sqlite3.Error as exc:
            return False, f"SQLite error: {exc}"

    def generate_sql(
        self,
        question: str,
        max_retries: int = 3,
        force_initial_failure: bool = False,
    ) -> GenerationResult:
        feedback: Optional[str] = None
        for attempt in range(1, max_retries + 1):
            prompt = self._build_prompt(question, feedback)
            self.console.rule(f"Attempt {attempt}")
            completion = self._call_model(prompt)
            sql = self._extract_sql(completion)
            if force_initial_failure and attempt == 1:
                feedback = "Synthetic failure injected for demo purposes."
                self.console.log(f"[red]Injected failure[/red]: treating SQL as invalid.")
                continue

            valid, error = self._validate_sql(sql)
            if not valid:
                feedback = error
                self.console.log(f"[red]Validation failed[/red]: {error}")
                continue

            executed, exec_error = self._execute_sql(sql)
            if not executed:
                feedback = exec_error
                self.console.log(f"[red]Execution failed[/red]: {exec_error}")
                continue

            self.console.log("[green]SQL validated and executed successfully[/green]")
            return GenerationResult(sql=sql)

        return GenerationResult(sql="", error=feedback or "Max retries exhausted.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Translate English questions into SQL using a tiny local model.",
    )
    parser.add_argument(
        "-q",
        "--question",
        type=str,
        help="Natural language question to translate.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum number of self-correction iterations.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a demo question with a forced initial failure to showcase the loop.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.question and not args.demo:
        raise SystemExit("Provide --question or use --demo.")

    expert = TinySQLExpert()

    if args.demo:
        question = (
            "Which gold tier users bought any electronics, and what product categories did they choose?"
        )
        result = expert.generate_sql(
            question,
            max_retries=args.max_retries,
            force_initial_failure=True,
        )
    else:
        result = expert.generate_sql(
            args.question,
            max_retries=args.max_retries,
        )

    if result.error:
        raise SystemExit(f"Failed to produce valid SQL: {result.error}")

    # Final output must be raw SQL only.
    print(result.sql)


if __name__ == "__main__":
    main()


