"""Tool registry. The factory may attach only what a brief actually needs.

Each tool declares:
  * description / when_to_use  -> shown to the selector LLM
  * need_signals               -> regex second opinion used to audit the LLM's choice
  * precondition(docs)         -> hard gate (e.g. no CSV in the corpus => no csv_lookup)
"""
from __future__ import annotations

import ast
import json
import math
import operator
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import pandas as pd
import requests

from .ingest import Document


@dataclass
class Tool:
    name: str
    description: str
    when_to_use: str
    args: dict[str, str]
    need_signals: str
    run: Callable[[dict, "ToolContext"], str]
    precondition: Callable[[list[Document]], tuple[bool, str]] = field(default=lambda docs: (True, "no precondition"))

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description, "args": self.args}


@dataclass
class ToolContext:
    tables: dict[str, pd.DataFrame]


# --------------------------------------------------------------------------- calculator
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_FUNCS = {"round": round, "min": min, "max": max, "abs": abs, "sum": lambda *a: sum(a),
          "sqrt": math.sqrt, "ceil": math.ceil, "floor": math.floor}


def safe_eval(expr: str) -> float:
    expr = expr.replace("^", "**").replace("×", "*").replace(",", "")
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", expr)

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError(f"unsupported expression element: {ast.dump(node)[:60]}")

    if len(expr) > 300:
        raise ValueError("expression too long")
    return ev(ast.parse(expr, mode="eval"))


def _calculator(args: dict, ctx: ToolContext) -> str:
    expr = str(args.get("expression", "")).strip()
    try:
        val = safe_eval(expr)
        if isinstance(val, float) and val.is_integer():
            val = int(val)
        elif isinstance(val, float):
            val = round(val, 6)
        return json.dumps({"expression": expr, "result": val})
    except Exception as e:  # noqa: BLE001
        return json.dumps({"expression": expr, "error": str(e)})


# --------------------------------------------------------------------------- csv lookup
def _match_col(df: pd.DataFrame, name: str) -> str | None:
    norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())  # noqa: E731
    n = norm(name)
    for c in df.columns:
        if norm(c) == n:
            return c
    for c in df.columns:
        if n and (n in norm(c) or norm(c) in n):
            return c
    return None


def _csv_lookup(args: dict, ctx: ToolContext) -> str:
    if not ctx.tables:
        return json.dumps({"error": "no tables available"})
    fname = args.get("file")
    name = next((k for k in ctx.tables if fname and (k == fname or k.endswith(str(fname)))), None) or next(iter(ctx.tables))
    df = ctx.tables[name]
    filters = args.get("filters") or {}
    if isinstance(filters, list):  # tolerate [{"column":..,"value":..}]
        filters = {f.get("column"): f.get("value") for f in filters if isinstance(f, dict)}
    out = df
    notes = []
    for col, val in filters.items():
        c = _match_col(out, col)
        if c is None:
            notes.append(f"unknown column '{col}' (columns: {list(df.columns)})")
            continue
        sval = str(val).strip().lower()
        series = out[c].astype(str).str.lower()
        exact = out[series == sval]
        out = exact if len(exact) else out[series.str.contains(re.escape(sval), na=False)]
    query = str(args.get("query") or "").strip()
    if query:
        q_toks = set(re.findall(r"[a-z0-9-]+", query.lower()))
        if q_toks:
            text = out.astype(str).agg(" ".join, axis=1).str.lower()
            score = text.apply(lambda t: sum(1 for q in q_toks if q in t))
            out = out[score > 0].assign(_s=score[score > 0]).sort_values("_s", ascending=False).drop(columns="_s")
    op = str(args.get("operation") or "rows").lower()
    col = _match_col(df, args["column"]) if args.get("column") else None
    result: dict = {"file": name, "matched_rows": int(len(out))}
    if op in {"count"}:
        result["count"] = int(len(out))
    elif op in {"sum", "min", "max", "mean"} and col:
        vals = pd.to_numeric(out[col], errors="coerce").dropna()
        result[op] = None if vals.empty else round(float(getattr(vals, op)()), 4)
        result["column"] = col
    limit = int(args.get("limit") or 8)
    result["rows"] = json.loads(out.head(min(limit, 25)).to_json(orient="records"))
    if notes:
        result["notes"] = notes
    return json.dumps(result, ensure_ascii=False)[:4000]


def _csv_precondition(docs: list[Document]) -> tuple[bool, str]:
    tabs = [d.name for d in docs if d.table is not None]
    return (bool(tabs), f"tabular files: {tabs}" if tabs else "no CSV/tabular file in the document folder")


# --------------------------------------------------------------------------- weather (open-meteo, keyless)
_WMO = {0: "clear", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "fog", 51: "drizzle",
        53: "drizzle", 55: "drizzle", 61: "rain", 63: "rain", 65: "heavy rain", 71: "snow", 73: "snow", 75: "heavy snow",
        80: "rain showers", 81: "rain showers", 82: "violent showers", 95: "thunderstorm", 96: "thunderstorm", 99: "thunderstorm"}


def _weather(args: dict, ctx: ToolContext) -> str:
    loc = str(args.get("location", "")).strip()
    if not loc:
        return json.dumps({"error": "location is required"})
    try:
        g = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                         params={"name": loc, "count": 1}, timeout=10).json()
        if not g.get("results"):
            return json.dumps({"error": f"location '{loc}' not found"})
        p = g["results"][0]
        f = requests.get("https://api.open-meteo.com/v1/forecast", timeout=10, params={
            "latitude": p["latitude"], "longitude": p["longitude"], "timezone": "auto", "forecast_days": 3,
            "current": "temperature_2m,wind_speed_10m,weather_code",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max,weather_code"}).json()
        cur = f.get("current", {})
        daily = f.get("daily", {})
        days = [{"date": d, "t_max_c": daily["temperature_2m_max"][i], "t_min_c": daily["temperature_2m_min"][i],
                 "precip_mm": daily["precipitation_sum"][i], "wind_max_kmh": daily["wind_speed_10m_max"][i],
                 "conditions": _WMO.get(daily["weather_code"][i], str(daily["weather_code"][i]))}
                for i, d in enumerate(daily.get("time", []))]
        return json.dumps({"location": f"{p['name']}, {p.get('country', '')}",
                           "current": {"temperature_c": cur.get("temperature_2m"), "wind_kmh": cur.get("wind_speed_10m"),
                                       "conditions": _WMO.get(cur.get("weather_code"), str(cur.get("weather_code")))},
                           "forecast": days, "source": "open-meteo.com"})
    except Exception as e:  # noqa: BLE001
        return json.dumps({"error": f"weather service unavailable: {e}"})


# --------------------------------------------------------------------------- current date
def _current_date(args: dict, ctx: ToolContext) -> str:
    now = datetime.now().astimezone()
    return json.dumps({"date": now.strftime("%Y-%m-%d"), "weekday": now.strftime("%A"),
                       "time": now.strftime("%H:%M"), "timezone": str(now.tzinfo),
                       "day_of_year": now.timetuple().tm_yday, "iso_week": now.isocalendar()[1]})


# --------------------------------------------------------------------------- registry
REGISTRY: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool(
            name="csv_lookup",
            description="Filter, search and aggregate rows of a tabular file (CSV/XLSX) from the knowledge folder.",
            when_to_use="The agent must answer questions about records in a table: look up items by code/name, "
                        "check stock/price/status fields, count or sum rows.",
            args={"file": "optional table file name", "filters": "object {column: value} (case-insensitive match)",
                  "query": "optional free-text search over rows", "operation": "rows | count | sum | min | max | mean",
                  "column": "column for sum/min/max/mean", "limit": "max rows (default 8)"},
            need_signals=r"\b(catalog(ue)?|inventory|stock|part(s)? (no|number)|sku|item code|price list|table|"
                         r"spreadsheet|records?|look ?up|lead time|spares?|quantity on hand)\b",
            run=_csv_lookup,
            precondition=_csv_precondition,
        ),
        Tool(
            name="calculator",
            description="Evaluate an arithmetic expression exactly (+ - * / % ** round min max sum sqrt).",
            when_to_use="Answers require arithmetic on numbers: totals, quantities x prices, pro-rata amounts, "
                        "percentages, unit conversions, date-free day counts.",
            args={"expression": "arithmetic expression, e.g. '12 * 45.5 * 1.18'"},
            need_signals=r"\b(calculat\w*|compute|total(s)?|cost(s)?|sum|budget|quote|order value|pro[- ]?rat\w*|"
                         r"percentage|how much would|multiply|reimburse\w* amount|price(s)?)\b",
            run=_calculator,
        ),
        Tool(
            name="weather",
            description="Current weather and 3-day forecast for a named place (open-meteo.com, keyless).",
            when_to_use="ONLY when the brief explicitly needs live weather/forecast information (e.g. port or "
                        "site conditions, outdoor operations planning).",
            args={"location": "city or port name"},
            need_signals=r"\b(weather|forecast|temperature|rain(fall)?|wind|storm|sea state|climate|"
                         r"meteorolog\w*)\b",
            run=_weather,
        ),
        Tool(
            name="current_date",
            description="Return today's date, weekday and time.",
            when_to_use="Answers depend on today's date: deadlines, 'how many days until', whether something has "
                        "expired, the current year or week.",
            args={},
            need_signals=r"\b(today|current date|deadline|due date|expir\w*|how (long|many days) (until|left)|"
                         r"this (week|month|year)|days remaining|as of now)\b",
            run=_current_date,
        ),
    ]
}


def describe_for_selection() -> str:
    return "\n".join(f"- {t.name}: {t.description} USE WHEN: {t.when_to_use}" for t in REGISTRY.values())


def describe_for_agent(names: list[str]) -> str:
    lines = []
    for n in names:
        t = REGISTRY[n]
        args = json.dumps(t.args) if t.args else "{}"
        lines.append(f"- {t.name}: {t.description}\n  args: {args}")
    return "\n".join(lines)


def run_tool(name: str, args: dict, ctx: ToolContext, allowed: list[str]) -> str:
    if name not in allowed:
        return json.dumps({"error": f"tool '{name}' is not attached to this agent"})
    if not isinstance(args, dict):
        args = {}
    try:
        return REGISTRY[name].run(args, ctx)
    except Exception as e:  # noqa: BLE001
        return json.dumps({"error": f"{name} failed: {e}"})
