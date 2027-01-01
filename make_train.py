"""Writes train_v2.jsonl = train.jsonl + rows for patterns v1 missed. CPU only."""
import json, random, sys
from pathlib import Path

rng = random.Random(7)
data_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/content/drive/MyDrive/qwen-sql-instruct/media_sql_data")
train = [json.loads(l) for l in (data_dir / "train.jsonl").open(encoding="utf-8")]
schema = train[0]["context"].split("\n")[0]

PRODUCTS = ["Aura", "BrandA", "BrandB", "Nova", "Pulse", "Sol", "Vertex", "Zenith"]
STATES = {"DL": "Delhi", "GJ": "Gujarat", "KA": "Karnataka", "KL": "Kerala", "MH": "Maharashtra",
          "MP": "Madhya Pradesh", "RJ": "Rajasthan", "TN": "Tamil Nadu", "UP": "Uttar Pradesh", "WB": "West Bengal"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
METRICS = {"spends": (["spend", "ad spend", "budget", "cash"], "SUM", "total_spends"),
           "impressions": (["impressions", "serves"], "SUM", "total_impressions"),
           "reach": (["reach", "eyeballs"], "MAX", "peak_reach")}

def period():
    """Returns (today, phrase, WHERE clause). 'last' phrases depend on today."""
    ty = rng.choice([2025, 2026, 2027, 2028])
    today = f"{ty}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    y, m = rng.randint(2024, 2027), rng.choice(MONTHS)
    kind = rng.choice(["year", "month", "quarter", "last_year", "last_month"])
    if kind == "year":
        return today, f"in {y}", f"year = {y}"
    if kind == "month":
        return today, f"in {m} {y}", f"year = {y} AND month = '{m}'"
    if kind == "quarter":
        q = rng.randint(1, 4)
        months = ", ".join(f"'{x}'" for x in MONTHS[3 * q - 3:3 * q])
        return today, f"in Q{q} {y}", f"year = {y} AND month IN ({months})"
    if kind == "last_year":
        return today, "last year", f"year = {ty - 1}"
    return today, f"last {m}", f"year = {ty - 1} AND month = '{m}'"

def row(question, today, sql):
    if rng.random() < 0.6:
        question = question.lower()
    return {"question": question, "context": f"{schema}\nToday: {today}", "answer": sql}

def product_and_state():
    metric = rng.choice(list(METRICS)); words, agg, col = METRICS[metric]
    today, when, where = period()
    p, (code, name), w = rng.choice(PRODUCTS), rng.choice(list(STATES.items())), rng.choice(words)
    s = rng.choice([name, code])
    q = rng.choice([f"{w} of {p} in {s} {when}", f"{p} {w} for {s} {when}", f"for {s}, how much {w} did {p} get {when}",
                    f"{s} numbers: {p} {w} {when}", f"need {p}'s {w} from {s} {when} pls"])
    return row(q, today, f"SELECT {agg}({metric}) AS {col} FROM media_metrics WHERE {where} AND product = '{p}' AND state = '{code}'")

def overall_total():
    metric = rng.choice(["spends", "impressions"]); words, agg, col = METRICS[metric]
    today, when, where = period(); w = rng.choice(words)
    q = rng.choice([f"one number for {w} across all products {when}", f"every state put together, {w} {when}",
                    f"grand total {w} over all brands {when}", f"overall {w} counting every region {when}"])
    return row(q, today, f"SELECT {agg}({metric}) AS {col} FROM media_metrics WHERE {where}")

def ranking():
    """Full list (no LIMIT) versus single winner or loser (LIMIT 1)."""
    metric = rng.choice(list(METRICS)); words, agg, col = METRICS[metric]
    today, when, where = period(); w = rng.choice(words)
    group = rng.choice(["product", "state", "month"])
    if group == "month" and "month" in where:
        where, when = where.split(" AND ")[0], f"in {where.split()[2]}"
    low = rng.random() < 0.5
    direction = "ASC" if low else "DESC"
    noun = rng.choice({"product": ["brand", "product"], "state": ["state", "region"], "month": ["month"]}[group])
    if rng.random() < 0.5:
        order = rng.choice(["ascending", "starting from the smallest"] if low else ["descending", "starting from the biggest"])
        q = rng.choice([f"list every {noun} by {w} {when}, {order}", f"{noun} wise {w} {when} {order}",
                        f"line up all {noun}s on {w} {when} {order}"])
        limit = ""
    else:
        word = rng.choice(["sank the most", "slumped hardest", "did the worst"] if low else ["did the best", "led", "crushed it"])
        q = rng.choice([f"which {noun} {word} on {w} {when}", f"the one {noun} that {word} for {w} {when}"])
        limit = " LIMIT 1"
    sql = (f"SELECT {group}, {agg}({metric}) AS {col} FROM media_metrics WHERE {where} "
           f"GROUP BY {group} ORDER BY {col} {direction}{limit}")
    return row(q, today, sql)

new = [f() for f, n in [(product_and_state, 900), (overall_total, 300), (ranking, 600)] for _ in range(n)]
rows = train + new
rng.shuffle(rows)
with (data_dir / "train_v2.jsonl").open("w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"train_v2.jsonl: {len(train)} + {len(new)} = {len(rows)} rows")
