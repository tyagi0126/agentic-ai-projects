TABLE_SELECTOR = """You map a business question to the database tables needed to answer it.

Tables:
{catalog}

Question: {question}

Include every table needed for joins (e.g. revenue by category needs order_items AND products).
Respond with JSON only: {{"tables": ["table_a", "table_b"]}}"""

SQL_WRITER = """You are an expert SQLite analyst. Write ONE read-only SQLite query that answers the question.

Rules:
- Use only the tables and columns in the schema below.
- Revenue = SUM(order_items.quantity * order_items.unit_price * (1 - order_items.discount)).
- Unless the question says otherwise, count only orders with status = 'completed' for sales and revenue.
- Dates are ISO strings: use strftime('%Y-%m', order_date) for months and strftime('%Y', order_date) for years.
- Give computed columns readable aliases and ROUND money to 2 decimals.
- Return just the SQL, with no explanation and no markdown.

Schema:
{schema}

Examples:
Q: Number of customers per region
SQL: SELECT region, COUNT(*) AS customers FROM customers GROUP BY region ORDER BY customers DESC

Q: Monthly completed orders in 2025
SQL: SELECT strftime('%Y-%m', order_date) AS month, COUNT(*) AS orders FROM orders WHERE status = 'completed' AND strftime('%Y', order_date) = '2025' GROUP BY month ORDER BY month

Question: {question}
SQL:"""

SQL_REPAIR = """The SQLite query below failed. Fix it so it answers the question.

Schema:
{schema}

Question: {question}

Failed SQL:
{sql}

Error:
{error}

Return only the corrected SQL, with no explanation and no markdown."""

ANSWER = """You are a data analyst. Answer the question in 1-3 sentences using the query result.
Quote the key numbers. If the result is empty, say no matching data was found.
Do not describe the SQL.

Question: {question}
SQL: {sql}
Result ({row_count} rows, showing up to 20):
{preview}

Answer:"""
