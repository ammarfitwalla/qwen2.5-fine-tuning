"""Deterministic synthetic dataset generator for media NL->SQL.

Grain: one row per (brand/product, state, month, year) with measures
spends, impressions, reach.

Basic rules enforced by construction:
  - spends, impressions: additive -> SUM(...) with GROUP BY when multiple rows
  - reach: non-additive -> MAX(reach) for ranking only; no SUM(reach), no totals
  - month: '=' for single month, IN (...) for ranges; never BETWEEN on strings
  - year: always explicit in the SQL (relative phrasing resolved from `today`)
  - output: SQL only; no CLARIFY
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
from pathlib import Path

MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
QUARTERS = {
    "Q1": ("January", "February", "March"),
    "Q2": ("April", "May", "June"),
    "Q3": ("July", "August", "September"),
    "Q4": ("October", "November", "December"),
}
BRANDS = ["BrandA", "BrandB", "Nova", "Pulse", "Vertex", "Sol", "Aura", "Zenith"]
STATES = {
    "DL": "Delhi", "MH": "Maharashtra", "KA": "Karnataka", "TN": "Tamil Nadu",
    "UP": "Uttar Pradesh", "GJ": "Gujarat", "RJ": "Rajasthan", "WB": "West Bengal",
    "MP": "Madhya Pradesh", "KL": "Kerala",
}
STATE_CODES = list(STATES)
YEARS = [2023, 2024, 2025, 2026, 2027, 2028]
TODAY = "2027-01-01"                                          # handwritten draft
TODAY_POOL = ["2025-03-01", "2026-06-15", "2027-01-01", "2027-09-30"]
TODAY_UNSEEN = "2028-02-10"                                   # held-out date test


def norm_q(q: str) -> str:
    """Case/punctuation-insensitive key for dedup across splits."""
    return re.sub(r"[^a-z0-9]+", " ", q.lower()).strip()

ROLES = ["product", "spends", "impressions", "reach", "state", "month", "year"]

# Canonical schema plus randomized identifier variants (table/column names).
SCHEMA_SPECS = [
    ("media_metrics", {"product": "product", "spends": "spends", "impressions": "impressions",
                       "reach": "reach", "state": "state", "month": "month", "year": "year"}),
    ("camp_2026", {"product": "brand_name", "spends": "ad_budget", "impressions": "serves",
                   "reach": "eyeballs", "state": "region", "month": "mon", "year": "yr"}),
    ("ad_perf", {"product": "brand", "spends": "spend_amt", "impressions": "imp_cnt",
                 "reach": "unique_users", "state": "geo", "month": "month_name", "year": "cal_year"}),
    ("reach_report", {"product": "sku", "spends": "cost", "impressions": "show_count",
                      "reach": "audience", "state": "state_code", "month": "cal_month", "year": "report_year"}),
    ("brand_monthly", {"product": "item_name", "spends": "budget_usd", "impressions": "ad_views",
                       "reach": "people_reached", "state": "location", "month": "mth", "year": "y"}),
    ("t_media_1", {"product": "c1", "spends": "c2", "impressions": "c3",
                   "reach": "c4", "state": "c5", "month": "c6", "year": "c7"}),
    ("marketing_facts", {"product": "brand_id", "spends": "total_spend", "impressions": "impressions_n",
                         "reach": "reach_n", "state": "state_name", "month": "month_txt", "year": "year_n"}),
    ("perf_view", {"product": "prod", "spends": "money", "impressions": "views_served",
                   "reach": "eyes", "state": "terr", "month": "period", "year": "fy"}),
    # Held-out schema identifiers (test_schemas only)
    (" quarterly_rollup ", {"product": "label", "spends": "outlay", "impressions": "servings",
                            "reach": "unique_reach", "state": "territory", "month": "m_name", "year": "yr_num"}),
    ("media_kpi", {"product": "brand_key", "spends": "spend_total", "impressions": "imp_total",
                   "reach": "aud_uniq", "state": "geo_code", "month": "mon_str", "year": "cal_yr"}),
    ("t_ads_9", {"product": "x_brand", "spends": "x_cost", "impressions": "x_imps",
                 "reach": "x_reach", "state": "x_state", "month": "x_month", "year": "x_year"}),
    ("campaign_stats", {"product": "product_name", "spends": "ad_spend", "impressions": "impression_cnt",
                        "reach": "reached", "state": "state_abbr", "month": "month_label", "year": "yr_int"}),
]

# Canonical schema reserved for the handwritten test set and eval DB.
CANONICAL_TABLE, CANONICAL_COLS = SCHEMA_SPECS[0]

TRAIN_SCHEMAS = list(range(0, 8))
HOLDOUT_SCHEMAS = list(range(8, 12))

# Slang dictionaries: train pool and held-out pool (for held-out-slang split).
SLANG_TRAIN = {
    "spends": ["spend", "ad spend", "budget", "cash"],
    "impressions": ["impressions", "serves", "times it showed up"],
    "reach": ["reach", "eyeballs", "how many saw it"],
    "product": ["product", "brand"],
    "state": ["state", "region"],
    "highest": ["highest", "most", "top"],
    "lowest": ["lowest", "least", "bottom"],
    "total": ["total", "combined", "altogether"],
    "by": ["by", "per", "for each"],
}
SLANG_HOLDOUT = {
    "spends": ["money we burned", "what we dropped", "bucks"],
    "impressions": ["show counts", "ad views"],
    "reach": ["eyes on it", "footprint"],
    "product": ["item", "sku"],
    "state": ["geo", "where"],
    "highest": ["popped off", "killing it", "on top"],
    "lowest": ["flopped", "tanked"],
    "total": ["all in", "summed up"],
    "by": ["split by", "breakdown for"],
}

TYPOS = {
    "which": "whhich", "total": "totl", "product": "prodct", "products": "prodcts",
    "impressions": "impresions", "highest": "highes", "desc": "descnd", "order": "ordr",
    "spend": "spnd", "reach": "rech", "brand": "brnd", "state": "stte",
}

# Held-out (op, metric, entity_filter, month_kind) patterns for test_templates.
HELD_OUT_PATTERNS = {
    ("grand_total", "impressions", "product", "list"),
    ("total_by_entity", "spends", "product", "list"),
    ("breakdown_by_state", "impressions", "none", "single"),
    ("bottom", "spends", "state", "year"),
}

# Held-out question phrasings for test_phrasing (never seen in train).
HELD_OUT_FRAMES = {
    "top1": ["can you pull the {superlative} {entity_word} {by_word} {metric_word} for {time}{filters}",
             "i need the {superlative} {entity_word} on {metric_word} for {time}{filters}"],
    "topN": ["can you pull the {rank_word} {limit} {rank_plural} {by_word} {metric_word} for {time}{filters}",
             "i need the {limit} {superlative} {rank_plural} on {metric_word} for {time}{filters}"],
    "total_by_entity": ["can you list {metric_word} {by_word} {plural} for {time}{filters}{order_suffix}",
                        "what's the {total_word} {metric_word} {by_word} {entity_word} for {time}{filters}{order_suffix}"],
    "grand_total": ["can you add up all the {metric_word} for {time}{filters}",
                    "give me the {total_word} {metric_word} for {time}{filters}"],
    "breakdown_by_state": ["can you break down {metric_word} {by_word} state for {time}{filters}{order_suffix}",
                           "show {metric_word} split by state for {time}{filters}{order_suffix}"],
}


def make_schema(idx: int) -> dict:
    table, cols = SCHEMA_SPECS[idx]
    table = table.strip()
    col_defs = []
    for role in ROLES:
        c = cols[role]
        typ = "REAL" if role == "spends" else "INTEGER" if role in ("impressions", "reach", "year") else "TEXT"
        col_defs.append(f"{c} {typ}")
    schema_sql = f"CREATE TABLE {table} ({', '.join(col_defs)})"
    glossary = ", ".join(f"{'spend' if role == 'spends' else role}→{cols[role]}" for role in ROLES)
    return {"idx": idx, "table": table, "cols": cols, "schema_sql": schema_sql, "glossary": glossary}


def pattern_key(spec: dict) -> tuple:
    ef = "both" if spec.get("product") and spec.get("state") else \
        "product" if spec.get("product") else "state" if spec.get("state") else "none"
    mf = spec["month_filter"]["kind"] if spec["month_filter"] else "year"
    return (spec["op"], spec["metric"], ef, mf)


def sample_spec(rng: random.Random, today: str, allowed_patterns=None, forbidden_patterns=None,
                relative_rate: float = 0.0) -> dict:
    """Sample a valid query spec respecting all basic rules."""
    target = rng.choice(sorted(allowed_patterns)) if allowed_patterns else None
    for _ in range(200):
        metric = target[1] if target else rng.choices(["spends", "impressions", "reach"],
                                                      weights=[4, 3, 2])[0]
        if metric == "reach":
            op = target[0] if target else rng.choice(["top", "bottom"])
            group_by = rng.choice(["product", "state"])
        else:
            op = target[0] if target else rng.choices(
                ["top", "bottom", "total_by_entity", "grand_total", "breakdown_by_state"],
                weights=[3, 2, 4, 2, 2],
            )[0]
            if op == "breakdown_by_state":
                group_by = "state"
            elif op == "grand_total":
                group_by = None
            else:
                group_by = rng.choice(["product", "state", "month", "month"])

        today_year = int(today[:4])
        if rng.random() < relative_rate:
            year = today_year - 1
            year_phrase = "last year"
        else:
            year = rng.choice([2024, 2025, 2026, 2027])
            year_phrase = None

        mf_kind = target[3] if target else rng.choices(["single", "list", "year"],
                                                      weights=[45, 25, 30])[0]
        if mf_kind == "single":
            month_filter = {"kind": "single", "month": rng.choice(MONTHS)}
        elif mf_kind == "list":
            if rng.random() < 0.6:
                q = rng.choice(list(QUARTERS))
                month_filter = {"kind": "list", "months": list(QUARTERS[q]), "label": q}
            else:
                month_filter = {"kind": "list", "months": sorted(
                    rng.sample(MONTHS, rng.randint(2, 4)), key=MONTHS.index)}
        else:
            month_filter = None

        # Resolve "last <month>" to the most recent occurrence, not always last year
        if year_phrase == "last year" and mf_kind == "single":
            m_idx = MONTHS.index(month_filter["month"])
            today_m_idx = int(today[5:7]) - 1
            if m_idx < today_m_idx:
                year = today_year

        ef = target[2] if target else rng.choices(["none", "product", "state", "both"],
                                                   weights=[60, 14, 14, 12])[0]
        product = rng.choice(BRANDS) if ef in ("product", "both") else None
        state = rng.choice(STATE_CODES) if ef in ("state", "both") else None

        spec = {
            "metric": metric, "op": op, "group_by": group_by,
            "year": year, "year_phrase": year_phrase, "today": today,
            "month_filter": month_filter, "product": product, "state": state,
            "order": "asc" if op == "bottom" else rng.choice(["desc", "desc", "asc"]),
            "limit": None,
        }
        if op in ("top", "bottom"):
            spec["limit"] = rng.choice([1, 1, 2, 3, 5])

        # Avoid degenerate slices (single group row) that make questions awkward
        if group_by == "month" and mf_kind == "single":
            continue
        if (group_by == "state" and state) or (group_by == "product" and product):
            continue

        key = pattern_key(spec)
        if forbidden_patterns is not None and key in forbidden_patterns:
            continue
        return spec
    raise RuntimeError("Could not sample a valid spec")


def compile_sql(spec: dict, schema: dict) -> str:
    """Single source of truth: spec + schema -> exact SQL."""
    c = schema["cols"]
    agg = "MAX" if spec["metric"] == "reach" else "SUM"
    alias = "peak_reach" if spec["metric"] == "reach" else f"total_{spec['metric']}"
    measure_col = c[spec["metric"]]

    where = [f"{c['year']} = {spec['year']}"]
    mf = spec["month_filter"]
    if mf and mf["kind"] == "single":
        where.append(f"{c['month']} = '{mf['month']}'")
    elif mf and mf["kind"] == "list":
        vals = ", ".join(f"'{m}'" for m in mf["months"])
        where.append(f"{c['month']} IN ({vals})")
    if spec["product"]:
        where.append(f"{c['product']} = '{spec['product']}'")
    if spec["state"]:
        where.append(f"{c['state']} = '{spec['state']}'")

    g = spec["group_by"]
    select_cols = [c[g]] if g else []
    select_cols.append(f"{agg}({measure_col}) AS {alias}")
    sql = f"SELECT {', '.join(select_cols)} FROM {schema['table']} WHERE {' AND '.join(where)}"
    if g:
        sql += f" GROUP BY {c[g]}"
    if spec["op"] in ("top", "bottom", "total_by_entity", "breakdown_by_state"):
        sql += f" ORDER BY {alias} {spec['order'].upper()}"
    if spec["limit"]:
        sql += f" LIMIT {spec['limit']}"
    return sql


def _time_phrase(spec: dict, rng: random.Random) -> str:
    year_part = spec["year_phrase"] if spec["year_phrase"] else str(spec["year"])
    mf = spec["month_filter"]
    if mf and mf["kind"] == "single":
        m = mf["month"]
        if rng.random() < 0.3:
            m = m.lower()
        if spec["year_phrase"]:
            return f"last {m}"
        return f"{m} {year_part}"
    if mf and mf["kind"] == "list":
        if "label" in mf:
            return f"{mf['label']} of {year_part}" if rng.random() < 0.6 else \
                   f"{', '.join(mf['months'][:-1])} and {mf['months'][-1]} {year_part}"
        return f"{', '.join(mf['months'][:-1])} and {mf['months'][-1]} {year_part}"
    return year_part


def render_question(spec: dict, rng: random.Random, use_holdout: bool = False,
                    slang_budget: int = 2, use_holdout_frames: bool = False) -> str:
    """Render a canonical intent into a casual/slang question (never touches SQL)."""
    def term(key: str, canonical: str) -> str:
        if slang_budget > 0 and rng.random() < 0.65:
            pool = SLANG_HOLDOUT if use_holdout else SLANG_TRAIN
            return rng.choice(pool[key])
        return canonical

    metric_word = term("spends" if spec["metric"] == "spends" else
                       "impressions" if spec["metric"] == "impressions" else "reach",
                       spec["metric"])
    is_desc = spec["order"] == "desc"
    superlative = term("highest" if is_desc else "lowest", "highest" if is_desc else "lowest")
    total_word = term("total", "total")
    by_word = term("by", "by")
    entity_word = term("product", "product") if spec["group_by"] in ("product", None) else \
                  term("state", "state") if spec["group_by"] == "state" else spec["group_by"]
    plural = {"product": "products", "brand": "brands", "item": "items", "sku": "skus",
              "state": "states", "region": "regions", "geo": "geos", "where": "wheres",
              "month": "month", "year": "year"}.get(entity_word, entity_word + "s")

    time = _time_phrase(spec, rng)
    filters = ""
    if spec["product"]:
        filters += f" for {spec['product']}"
    if spec["state"]:
        code = spec["state"]
        st = STATES[code] if rng.random() < 0.45 else code
        if rng.random() < 0.25:
            st = st.lower()
        filters += f" in {st}"
    order_suffix = " in desc order" if spec["order"] == "desc" and spec["op"] in ("total_by_entity", "breakdown_by_state") else \
                   " in asc order" if spec["order"] == "asc" and spec["op"] in ("total_by_entity", "breakdown_by_state") else ""
    if spec["order"] == "desc" and rng.random() < 0.4:
        order_suffix = ""  # plain "spend by state" means a full list, biggest first

    op = spec["op"]
    if op in ("top", "bottom") and spec["limit"] == 1:
        top_frames = [
            f"which {entity_word} got the {superlative} {metric_word} for {time}{filters}",
            f"{superlative} {entity_word} {by_word} {metric_word} for {time}{filters}",
            f"gimme the {superlative} {entity_word} on {metric_word} for {time}{filters}",
        ]
    else:
        rank_word = "top" if is_desc else "bottom"
        rank_plural = {"month": "months", "year": "years"}.get(plural, plural)
        top_frames = [
            f"{rank_word} {spec['limit']} {rank_plural} {by_word} {metric_word} for {time}{filters}",
            f"gimme the {spec['limit']} {superlative} {rank_plural} on {metric_word} for {time}{filters}",
        ]
    frames = {
        "top": top_frames,
        "total_by_entity": [
            f"{total_word} {metric_word} {by_word} {plural}{order_suffix} {time}{filters}",
            f"{metric_word} {by_word} {entity_word} for {time}{filters}{order_suffix}",
            f"show {metric_word} for each {entity_word} for {time}{filters}{order_suffix}",
        ],
        "grand_total": [
            f"{total_word} {metric_word} {time}{filters}",
            f"{total_word} {metric_word} for all brands {time}{filters}",
            f"all brands combined {metric_word} {time}{filters}",
            f"{total_word} {metric_word} for all states {time}{filters}",
            f"{total_word} {metric_word} for all {time}{filters}".replace("all ", "all "),
            f"how much {metric_word} {time}{filters} all in",
        ],
        "breakdown_by_state": [
            f"{metric_word} breakdown {by_word} state {time}{filters}{order_suffix}",
            f"{total_word} {metric_word} {by_word} state {time}{filters}{order_suffix}",
        ],
    }
    if spec["product"]:
        frames["grand_total"] = [f for f in frames["grand_total"] if "all brands" not in f]
    if spec["state"]:
        frames["grand_total"] = [f for f in frames["grand_total"] if "all states" not in f]
    if use_holdout_frames:
        env = dict(superlative=superlative, entity_word=entity_word, by_word=by_word,
                   metric_word=metric_word, time=time, filters=filters,
                   plural=plural, order_suffix=order_suffix, total_word=total_word,
                   rank_word="top" if is_desc else "bottom",
                   rank_plural={"month": "months", "year": "years"}.get(plural, plural),
                   limit=spec["limit"])
        key = "topN" if op in ("top", "bottom") and spec["limit"] and spec["limit"] > 1 else \
              "top1" if op in ("top", "bottom") else op
        q = rng.choice(HELD_OUT_FRAMES[key]).format(**env)
    else:
        q = rng.choice(frames["top" if op in ("top", "bottom") else op])

    # Surface noise
    if slang_budget > 0:
        if rng.random() < 0.75:
            q = q.lower()
        if rng.random() < 0.35:
            words = q.split()
            for i, w in enumerate(words):
                clean = w.strip("?.,")
                if clean in TYPOS and rng.random() < 0.5:
                    words[i] = w.replace(clean, TYPOS[clean])
                    break
            q = " ".join(words)
        if rng.random() < 0.15:
            q += rng.choice([" pls", " thx", "?"])
    return q.strip()


def build_eval_db(schema: dict, seed: int = 0) -> sqlite3.Connection:
    """SQLite DB with all 12 months, multiple states, several years, ties, uneven rows."""
    rng = random.Random(seed)
    db = sqlite3.connect(":memory:")
    db.executescript(schema["schema_sql"])
    c = schema["cols"]
    # Deliberate ties: BrandA & BrandB have identical spends for May 2026 in DL.
    for year in YEARS:
        for month in MONTHS:
            for state in STATES:
                for brand in BRANDS:
                    spends = round(rng.uniform(50, 500), 2)
                    impressions = rng.randint(100, 5000)
                    reach = rng.randint(1000, 100000)
                    if year == 2026 and month == "May" and state == "DL" and brand in ("BrandA", "BrandB"):
                        spends = 250.0
                    # Distinct peak reach per brand for unambiguous MAX(reach) ranking in May 2026
                    if year == 2026 and month == "May" and state == "MH":
                        reach = 1000 + BRANDS.index(brand) * 50
                    db.execute(
                        f'INSERT INTO {schema["table"]} VALUES (?,?,?,?,?,?,?)',
                        (brand, spends, impressions, reach, state, month, year),
                    )
    db.commit()
    return db


def run_sql(db: sqlite3.Connection, sql: str):
    if not sql.lstrip().lower().startswith(("select", "with")):
        return None
    try:
        return db.execute(sql).fetchall()
    except Exception:
        return None


def exec_match(db: sqlite3.Connection, gold: str, pred: str):
    g, p = run_sql(db, gold), run_sql(db, pred)
    if g is None:
        return None
    if p is None:
        return False
    # Preserve ORDER BY ordering for ranking queries; sort only unordered results.
    if "order by" in gold.lower():
        return g == p
    return sorted(g, key=repr) == sorted(p, key=repr)


def check_rules(sql: str):
    low = sql.lower()
    assert low.startswith("select"), sql
    assert " between " not in low, sql
    assert "sum(reach" not in low and "sum(eyeballs" not in low, sql
    assert re.search(r"=\s*20\d\d", low), sql


def generate_split(name: str, n: int, seed: int, schema_idxs: list[int],
                   holdout_slang: bool = False, allowed_patterns=None,
                   forbidden_patterns=None, today_pool=None, simple: bool = False,
                   use_holdout_frames: bool = False, intents: list | None = None,
                   exclude_questions: set | None = None,
                   relative_rate: float | None = None) -> list[dict]:
    rng = random.Random(seed)
    today_pool = today_pool or (TODAY_POOL if simple
                                else ["2026-06-15", "2027-01-01", "2027-03-10", "2027-12-31"])
    canonical = make_schema(0)
    rows = []
    seen = set()
    while len(rows) < n:
        today = rng.choice(today_pool)
        simple_context = canonical["schema_sql"] + f"\nToday: {today}"
        schema = canonical if simple else make_schema(rng.choice(schema_idxs))
        spec = sample_spec(rng, today, allowed_patterns=allowed_patterns,
                           forbidden_patterns=forbidden_patterns,
                           relative_rate=(0.12 if simple else 0.25) if relative_rate is None
                           else relative_rate)
        sql = compile_sql(spec, schema)
        check_rules(sql)
        q = render_question(spec, rng, use_holdout=holdout_slang,
                            slang_budget=rng.randint(0, 3),
                            use_holdout_frames=use_holdout_frames)
        nq = norm_q(q)
        key = (sql, nq)
        if key in seen:
            continue
        if exclude_questions is not None:
            if nq in exclude_questions:
                continue
            exclude_questions.add(nq)
        seen.add(key)
        if simple:
            rows.append({"question": q, "context": simple_context, "answer": sql})
            if intents is not None:
                intents.append({"split": name, "question": q,
                                "context": simple_context, "intent": spec})
        else:
            rows.append({
                "split": name, "schema": schema["schema_sql"],
                "glossary": schema["glossary"], "today": today,
                "table": schema["table"], "cols": schema["cols"],
                "question": q, "sql": sql, "intent": spec,
            })
    return rows


def _fill(obj, vals):
    if isinstance(obj, str):
        return obj.format(**vals)
    if isinstance(obj, dict):
        return {k: _fill(v, vals) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_fill(x, vals) for x in obj]
    return obj


def draft_handwritten_test(simple: bool = False) -> list[dict]:
    """120 authored question/spec pairs (3 concrete variants each).

    DRAFT: must be reviewed/signed off by real media staff before the 95% pass mark.
    """
    s = make_schema(0)
    simple_context = s["schema_sql"] + f"\nToday: {TODAY}"
    vs = [
        {"month": "May", "m2": "June", "year": 2026, "state": "MH",
         "state_full": "Maharashtra", "product": "BrandA"},
        {"month": "June", "m2": "July", "year": 2025, "state": "DL",
         "state_full": "Delhi", "product": "Nova"},
        {"month": "November", "m2": "December", "year": 2024, "state": "KA",
         "state_full": "Karnataka", "product": "Pulse"},
    ]
    Q2 = {"kind": "list", "months": ["April", "May", "June"]}
    Q3 = {"kind": "list", "months": ["July", "August", "September"]}
    Q1 = {"kind": "list", "months": ["January", "February", "March"]}
    Q4 = {"kind": "list", "months": ["October", "November", "December"]}
    SM = lambda m: {"kind": "single", "month": m}
    TWO = lambda m1, m2: {"kind": "list", "months": [m1, m2]}

    authored = [
        ("whhich product got the highest eyeballs for {month} {year}",
         {"metric": "reach", "op": "top", "group_by": "product", "limit": 1,
          "year": "{year}", "month_filter": SM("{month}")}),
        ("total spend by products in desc order for {month} {year}",
         {"metric": "spends", "op": "total_by_entity", "group_by": "product",
          "year": "{year}", "month_filter": SM("{month}")}),
        ("which state burned the most cash in {year}",
         {"metric": "spends", "op": "top", "group_by": "state", "limit": 1,
          "year": "{year}"}),
        ("what did {product} spend in {state} in {month} {year}",
         {"metric": "spends", "op": "grand_total", "year": "{year}",
          "month_filter": SM("{month}"), "product": "{product}", "state": "{state}"}),
        ("gimme the impressions per product for q2 of {year}",
         {"metric": "impressions", "op": "total_by_entity", "group_by": "product",
          "year": "{year}", "month_filter": Q2}),
        ("total impressions for all brands in {year}",
         {"metric": "impressions", "op": "grand_total", "year": "{year}"}),
        ("which product got the lowest reach in {state_full} for {year}",
         {"metric": "reach", "op": "bottom", "group_by": "product", "order": "asc",
          "limit": 1, "year": "{year}", "state": "{state}"}),
        ("spend by state in desc order for {month} {year}",
         {"metric": "spends", "op": "total_by_entity", "group_by": "state",
          "year": "{year}", "month_filter": SM("{month}")}),
        ("total cash for all brands in {month} {year}",
         {"metric": "spends", "op": "grand_total", "year": "{year}",
          "month_filter": SM("{month}")}),
        ("top 3 products by impressions for {year}",
         {"metric": "impressions", "op": "top", "group_by": "product", "limit": 3,
          "year": "{year}"}),
        ("bottom 2 states by spend for q3 of {year}",
         {"metric": "spends", "op": "bottom", "group_by": "state", "order": "asc",
          "limit": 2, "year": "{year}", "month_filter": Q3}),
        ("total spend by month in {year} in desc order",
         {"metric": "spends", "op": "total_by_entity", "group_by": "month",
          "year": "{year}"}),
        ("money we burned by state for {month} {year}",
         {"metric": "spends", "op": "total_by_entity", "group_by": "state",
          "year": "{year}", "month_filter": SM("{month}")}),
        ("which product popped off on reach for {month} {year}",
         {"metric": "reach", "op": "top", "group_by": "product", "limit": 1,
          "year": "{year}", "month_filter": SM("{month}")}),
        ("how much did we spend in {state_full} for {month} {year}?",
         {"metric": "spends", "op": "grand_total", "year": "{year}",
          "month_filter": SM("{month}"), "state": "{state}"}),
        ("totl impressions for each state in {month} {year} in asc order",
         {"metric": "impressions", "op": "total_by_entity", "group_by": "state",
          "order": "asc", "year": "{year}", "month_filter": SM("{month}")}),
        ("which region got the top reach for q1 of {year}",
         {"metric": "reach", "op": "top", "group_by": "state", "limit": 1,
          "year": "{year}", "month_filter": Q1}),
        ("gimme the 5 lowest products on spend for {year}",
         {"metric": "spends", "op": "bottom", "group_by": "product", "order": "asc",
          "limit": 5, "year": "{year}"}),
        ("which product had the most eyes on it in {state} for {month} {year}",
         {"metric": "reach", "op": "top", "group_by": "product", "limit": 1,
          "year": "{year}", "month_filter": SM("{month}"), "state": "{state}"}),
        ("show spends split by state for {month} and {m2} {year}",
         {"metric": "spends", "op": "total_by_entity", "group_by": "state",
          "year": "{year}", "month_filter": TWO("{month}", "{m2}")}),
        ("what's the all in spend for {year} pls",
         {"metric": "spends", "op": "grand_total", "year": "{year}"}),
        ("impresions by state for {month} {year} in asc order",
         {"metric": "impressions", "op": "total_by_entity", "group_by": "state",
          "order": "asc", "year": "{year}", "month_filter": SM("{month}")}),
        ("bottom 3 products by serves for {month} {year}",
         {"metric": "impressions", "op": "bottom", "group_by": "product",
          "order": "asc", "limit": 3, "year": "{year}", "month_filter": SM("{month}")}),
        ("spend for {product} in {state} for {year}",
         {"metric": "spends", "op": "grand_total", "year": "{year}",
          "product": "{product}", "state": "{state}"}),
        ("which product had the most eyes on it for q4 of {year}",
         {"metric": "reach", "op": "top", "group_by": "product", "limit": 1,
          "year": "{year}", "month_filter": Q4}),
        ("whhich state tanked on spend for {month} {year}",
         {"metric": "spends", "op": "bottom", "group_by": "state", "order": "asc",
          "limit": 1, "year": "{year}", "month_filter": SM("{month}")}),
        ("total spend by month in desc order for q2 of {year}",
         {"metric": "spends", "op": "total_by_entity", "group_by": "month",
          "year": "{year}", "month_filter": Q2}),
        ("top 2 regions by cash for {year}",
         {"metric": "spends", "op": "top", "group_by": "state", "limit": 2,
          "year": "{year}"}),
        ("which product got the lowest impressions in {state_full} for {month} {year}",
         {"metric": "impressions", "op": "bottom", "group_by": "product",
          "order": "asc", "limit": 1, "year": "{year}",
          "month_filter": SM("{month}"), "state": "{state}"}),
        ("summed up impressions for all states in {month} {year}",
         {"metric": "impressions", "op": "grand_total", "year": "{year}",
          "month_filter": SM("{month}")}),
        ("which product had the highest reach in {state_full} for {month} {year}",
         {"metric": "reach", "op": "top", "group_by": "product", "limit": 1,
          "year": "{year}", "month_filter": SM("{month}"), "state": "{state}"}),
        ("what did {product} spend in {state_full} for q2 of {year}",
         {"metric": "spends", "op": "grand_total", "year": "{year}",
          "month_filter": Q2, "product": "{product}", "state": "{state}"}),
        ("give me the total serves for {product} in {month} {year}",
         {"metric": "impressions", "op": "grand_total", "year": "{year}",
          "month_filter": SM("{month}"), "product": "{product}"}),
        ("which state had the lowest reach for {month} {year}",
         {"metric": "reach", "op": "bottom", "group_by": "state", "order": "asc",
          "limit": 1, "year": "{year}", "month_filter": SM("{month}")}),
        ("top 4 states by budget for {year}",
         {"metric": "spends", "op": "top", "group_by": "state", "limit": 4,
          "year": "{year}"}),
        ("show total spend for each product in {state_full} for {year} in desc order",
         {"metric": "spends", "op": "total_by_entity", "group_by": "product",
          "year": "{year}", "state": "{state}"}),
        ("which state burned the most cash last year in {month}",
         {"metric": "spends", "op": "top", "group_by": "state", "limit": 1,
          "year": 2026, "year_phrase": "last year", "month_filter": SM("{month}")}),
        ("what did {product} spend in {state_full} last {month}",
         {"metric": "spends", "op": "grand_total", "year": 2026,
          "year_phrase": "last year", "month_filter": SM("{month}"),
          "product": "{product}", "state": "{state}"}),
        ("gimme the impressions per product for q2 of last year in {state_full}",
         {"metric": "impressions", "op": "total_by_entity", "group_by": "product",
          "year": 2026, "year_phrase": "last year", "month_filter": Q2,
          "state": "{state}"}),
        ("total spend for all brands in {month} last year",
         {"metric": "spends", "op": "grand_total", "year": 2026,
          "year_phrase": "last year", "month_filter": SM("{month}")}),
    ]
    db = build_eval_db(s)
    out = []
    base = {"today": TODAY, "year_phrase": None, "month_filter": None,
            "product": None, "state": None, "group_by": None,
            "order": "desc", "limit": None}
    for q_tpl, spec_tpl in authored:
        for v in vs:
            q = q_tpl.format(**v)
            spec = {**base, **_fill(spec_tpl, v)}
            sql = compile_sql(spec, s)
            check_rules(sql)
            assert run_sql(db, sql) is not None, sql
            if simple:
                out.append({"question": q, "context": simple_context, "answer": sql})
            else:
                out.append({"split": "handwritten", "schema": s["schema_sql"],
                            "glossary": s["glossary"], "today": TODAY,
                            "table": s["table"], "cols": s["cols"],
                            "question": q, "sql": sql, "intent": spec})
    return out


def write_jsonl(path: Path, rows: list[dict]):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="media_sql_data")
    ap.add_argument("--format", choices=["simple", "rich"], default="simple",
                    help="simple = exact {question, context, answer}; rich = extra glossary/today/intent")
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-val", type=int, default=800)
    ap.add_argument("--n-test-slang", type=int, default=600)
    ap.add_argument("--n-test-templates", type=int, default=600)
    ap.add_argument("--n-test-schemas", type=int, default=600)
    ap.add_argument("--n-test-phrasing", type=int, default=600)
    ap.add_argument("--n-test-unseen-date", type=int, default=300)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    simple = args.format == "simple"

    if simple:
        intents = []
        used_q = set()
        hw = draft_handwritten_test(simple=True)
        used_q.update(norm_q(r["question"]) for r in hw)
        splits = {
            "train": generate_split("train", args.n_train, 42, [0],
                                    forbidden_patterns=HELD_OUT_PATTERNS,
                                    simple=True, intents=intents, exclude_questions=used_q),
            "val": generate_split("val", args.n_val, 43, [0],
                                  forbidden_patterns=HELD_OUT_PATTERNS,
                                  simple=True, intents=intents, exclude_questions=used_q),
            "test_slang": generate_split("test_slang", args.n_test_slang, 44, [0],
                                         holdout_slang=True,
                                         forbidden_patterns=HELD_OUT_PATTERNS,
                                         simple=True, intents=intents, exclude_questions=used_q),
            "test_templates": generate_split("test_templates", args.n_test_templates, 45, [0],
                                             allowed_patterns=HELD_OUT_PATTERNS,
                                             simple=True, intents=intents, exclude_questions=used_q),
            "test_phrasing": generate_split("test_phrasing", args.n_test_phrasing, 46, [0],
                                            forbidden_patterns=HELD_OUT_PATTERNS,
                                            simple=True, use_holdout_frames=True,
                                            intents=intents, exclude_questions=used_q),
            "test_unseen_date": generate_split("test_unseen_date", args.n_test_unseen_date, 47, [0],
                                               forbidden_patterns=HELD_OUT_PATTERNS,
                                               today_pool=[TODAY_UNSEEN], relative_rate=1.0,
                                               simple=True, intents=intents,
                                               exclude_questions=used_q),
            "handwritten_test": hw,
        }
        write_jsonl(out / "intents.jsonl", intents)
        print(f"intents: {len(intents)} rows -> {out / 'intents.jsonl'} (separate, optional track B)")
    else:
        splits = {
            "train": generate_split("train", args.n_train, 42, TRAIN_SCHEMAS,
                                    forbidden_patterns=HELD_OUT_PATTERNS),
            "val": generate_split("val", args.n_val, 43, TRAIN_SCHEMAS,
                                  forbidden_patterns=HELD_OUT_PATTERNS),
            "test_slang": generate_split("test_slang", args.n_test_slang, 44, TRAIN_SCHEMAS,
                                         holdout_slang=True, forbidden_patterns=HELD_OUT_PATTERNS),
            "test_templates": generate_split("test_templates", args.n_test_templates, 45, TRAIN_SCHEMAS,
                                             allowed_patterns=HELD_OUT_PATTERNS),
            "test_schemas": generate_split("test_schemas", args.n_test_schemas, 46, HOLDOUT_SCHEMAS,
                                           forbidden_patterns=HELD_OUT_PATTERNS),
            "handwritten_test": draft_handwritten_test(simple=False),
        }

    for name, rows in splits.items():
        write_jsonl(out / f"{name}.jsonl", rows)
        print(f"{name}: {len(rows)} rows -> {out / (name + '.jsonl')}")

    # Sanity check every row against its own schema's eval DB
    schema_by_sql = {make_schema(i)["schema_sql"]: make_schema(i)
                     for i in range(len(SCHEMA_SPECS))}
    db_cache = {}
    checked = 0
    for rows in splits.values():
        for r in rows:
            key = make_schema(0)["schema_sql"] if simple else r["schema"]
            if key not in db_cache:
                db_cache[key] = build_eval_db(schema_by_sql[key])
            gold = r["answer"] if simple else r["sql"]
            assert exec_match(db_cache[key], gold, gold) is True, gold
            checked += 1
    print(f"Validated {checked} SQL statements against SQLite.")

    print("\nSample train rows:")
    for r in splits["train"][:5]:
        print(f"  Q: {r['question']}")
        print(f"  S: {r['context'] if simple else r['schema']}")
        print(f"  A: {r['answer'] if simple else r['sql']}\n")


if __name__ == "__main__":
    main()
