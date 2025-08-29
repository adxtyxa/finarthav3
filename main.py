# app.py
# Streamlit + Groq + Granite (one feature) + yfinance + matplotlib
# FinBuddy: India-focused conversational finance assistant

import os
import sys
import json
import math
from datetime import datetime, date
from typing import Dict, Any, List, Optional

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf

# --- External clients (graceful fallbacks if missing) ---
try:
    from groq import Groq
except Exception:
    Groq = None

try:
    from gradio_client import Client as GradioClient
except Exception:
    GradioClient = None

# =========================
# Page / Theming / Utilities
# =========================
st.set_page_config(
    page_title="FinBuddy — India",
    page_icon="💸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Simple CSS to be both light/dark friendly (uses theme vars)
st.markdown("""
<style>
/* Card-like containers */
.fin-card {
  border-radius: 16px;
  padding: 16px;
  border: 1px solid rgba(128,128,128,0.2);
  background: var(--background-color);
  box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
/* Chat bubbles */
.fin-user {
  background: rgba(0, 112, 243, 0.10);
  border-left: 4px solid rgba(0, 112, 243, 0.50);
  border-radius: 12px;
  padding: 10px 12px;
}
.fin-assistant {
  background: rgba(0, 200, 70, 0.08);
  border-left: 4px solid rgba(0, 200, 70, 0.45);
  border-radius: 12px;
  padding: 10px 12px;
}
/* Subtle badgy pills */
.pill {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 12px;
  border: 1px solid rgba(127,127,127,0.25);
}
</style>
""", unsafe_allow_html=True)

# =========================
# Secrets / API Keys
# =========================
GROQ_API_KEY = (st.secrets.get("GROQ_API_KEY") if hasattr(st, "secrets") else None) or os.getenv("GROQ_API_KEY")
groq_client = None
if Groq and GROQ_API_KEY:
    try:
        groq_client = Groq(api_key=GROQ_API_KEY)
    except Exception as e:
        st.sidebar.error(f"Groq init failed: {e}")

# Granite client (optional; used for exactly one feature: budget categorisation)
granite_client = None
if GradioClient:
    try:
        granite_client = GradioClient("ad1xya/granite-api")  # if unavailable, we'll fallback
    except Exception:
        granite_client = None

# =========================
# App State
# =========================
if "messages" not in st.session_state:
    st.session_state.messages: List[Dict[str, Any]] = [
        {
            "role": "assistant",
            "content": (
                "👋 **Namaste! I’m FinBuddy** — your India-focused finance assistant.\n\n"
                "I can help with:\n"
                "• Live budgeting (add expenses/income, track categories)\n"
                "• Income forecasting\n"
                "• Visualisations (spending, income trends)\n"
                "• Stock lookups (NSE/BSE via Yahoo Finance)\n"
                "• Tax tips & a quick calculator (₹)\n\n"
                "Try: _“Add expense ₹250 groceries”_, _“Set monthly budget food ₹5000”_,\n"
                "_“Forecast my income for next 12 months”_, _“Stock TCS 1y chart”_,\n"
                "_“Tax compute salary 12L old regime 80C 1.5L 80D 25k”_."
            ),
        }
    ]

if "transactions" not in st.session_state:
    # columns: date, type (expense/income), amount, category, note
    st.session_state.transactions = pd.DataFrame(columns=["date", "type", "amount", "category", "note"])

if "monthly_budgets" not in st.session_state:
    # per-category monthly budgets
    st.session_state.monthly_budgets: Dict[str, float] = {}

if "preferences" not in st.session_state:
    st.session_state.preferences = {"default_currency": "INR", "location": "India"}

# =========================
# Domain Utilities
# =========================

INDIAN_CATEGORIES = [
    "groceries", "food", "rent", "utilities", "fuel", "transport", "shopping",
    "health", "education", "investments", "entertainment", "travel", "bills",
    "emi", "others"
]

def inr(amount: float) -> str:
    # Indian number formatting (approx)
    try:
        amount = float(amount)
    except Exception:
        return f"₹{amount}"
    s = f"{amount:,.2f}"
    # Convert 12,34,567.89 pattern
    x = s.split(".")
    int_part = x[0].replace(",", "")
    if len(int_part) <= 3:
        res = int_part
    else:
        res = int_part[-3:]
        int_part = int_part[:-3]
        while len(int_part) > 2:
            res = int_part[-2:] + "," + res
            int_part = int_part[:-2]
        if int_part:
            res = int_part + "," + res
    return f"₹{res}{'.' + x[1] if len(x) > 1 else ''}"

# =========================
# Tooling inside the chat
# =========================

def add_transaction(amount: float, ttype: str, category: str, note: str = "", when: Optional[date] = None) -> Dict[str, Any]:
    """Add a transaction to state."""
    if when is None:
        when = date.today()
    row = {
        "date": pd.to_datetime(when),
        "type": ttype.lower(),  # "expense" or "income"
        "amount": float(amount),
        "category": category.lower(),
        "note": note,
    }
    st.session_state.transactions = pd.concat([st.session_state.transactions, pd.DataFrame([row])], ignore_index=True)
    return {"status": "ok", "added": row}

def get_transactions_summary(period: str = "month") -> Dict[str, Any]:
    """Return summary aggregates for current period."""
    df = st.session_state.transactions.copy()
    if df.empty:
        return {"status": "ok", "total_expense": 0.0, "total_income": 0.0, "net": 0.0, "by_cat": {}}

    df["date"] = pd.to_datetime(df["date"])
    today = pd.Timestamp.today().normalize()

    if period == "month":
        mask = (df["date"].dt.year == today.year) & (df["date"].dt.month == today.month)
    elif period == "year":
        mask = (df["date"].dt.year == today.year)
    else:
        mask = pd.Series(True, index=df.index)

    dff = df[mask]
    total_expense = dff.loc[dff["type"] == "expense", "amount"].sum()
    total_income = dff.loc[dff["type"] == "income", "amount"].sum()
    net = total_income - total_expense

    by_cat = dff[dff["type"] == "expense"].groupby("category")["amount"].sum().to_dict()

    return {
        "status": "ok",
        "total_expense": float(total_expense),
        "total_income": float(total_income),
        "net": float(net),
        "by_cat": by_cat,
    }

def set_monthly_budget(category: str, amount: float) -> Dict[str, Any]:
    st.session_state.monthly_budgets[category.lower()] = float(amount)
    return {"status": "ok", "category": category.lower(), "amount": float(amount)}

def stock_lookup(symbol: str, period: str = "1y", interval: str = "1d") -> Dict[str, Any]:
    """Fetch Yahoo Finance data. Users can give Indian tickers, e.g., TCS.NS, RELIANCE.NS."""
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period=period, interval=interval)
        info = ticker.info if hasattr(ticker, "info") else {}
        return {"status": "ok", "hist": hist, "info": info}
    except Exception as e:
        return {"status": "error", "error": str(e)}

def granite_categorise(prompt: str) -> str:
    """
    Uses Granite for ONE feature: natural-language budget categorisation.
    Given a user phrase like 'spent 250 on petrol', return a category (e.g., 'fuel').
    Fallback to a simple rule-based classifier if Granite isn't reachable.
    """
    # Preferred path: Granite client (best-effort)
    if granite_client:
        try:
            # Common Gradio spaces expose a /predict or /generate endpoint.
            # We'll try both safely.
            try:
                out = granite_client.predict(prompt, api_name="/generate")
            except Exception:
                out = granite_client.predict(prompt, api_name="/predict")
            if isinstance(out, (list, tuple)) and out:
                out = out[0]
            if isinstance(out, str) and len(out) <= 32:
                return out.strip().lower()
        except Exception:
            pass

    # Fallback: simple heuristics
    p = prompt.lower()
    mapping = {
        "petrol": "fuel", "diesel": "fuel", "fuel": "fuel",
        "rent": "rent", "house": "rent",
        "electricity": "utilities", "water": "utilities", "wifi": "utilities", "internet": "utilities", "mobile": "utilities",
        "hospital": "health", "medicine": "health", "doctor": "health",
        "school": "education", "college": "education", "fees": "education",
        "zomato": "food", "swiggy": "food", "restaurant": "food", "cafe": "food", "snacks": "food",
        "grocery": "groceries", "groceries": "groceries", "bigbasket": "groceries", "dmart": "groceries",
        "uber": "transport", "ola": "transport", "metro": "transport", "bus": "transport", "cab": "transport",
        "movie": "entertainment", "netflix": "entertainment", "spotify": "entertainment",
        "amazon": "shopping", "myntra": "shopping", "flipkart": "shopping",
        "sip": "investments", "mutual fund": "investments", "fd": "investments", "stock": "investments", "nps": "investments",
        "emi": "emi",
        "flight": "travel", "train": "travel", "hotel": "travel",
        "premium": "bills", "insurance": "bills",
        "salary": "income", "freelance": "income", "stipend": "income",
    }
    for k, v in mapping.items():
        if k in p:
            return v
    return "others"

# =========================
# Tax Calculator (India)
# =========================

def compute_indian_tax(
    annual_income: float,
    regime: str = "new",
    deductions_80C: float = 0.0,
    deductions_80D: float = 0.0,
    hra_exempt: float = 0.0,
    other_deductions: float = 0.0,
    is_salaried: bool = True,
) -> Dict[str, Any]:
    """
    Simplified calculator for FY 2024-25 (AY 2025-26) assumptions.
    New regime default; includes ₹50,000 standard deduction for salaried under new regime.
    No surcharge calculation (for >₹50L) included here to keep it simple.
    4% cess applied.
    """
    regime = regime.lower().strip()
    gross = float(annual_income)

    std_deduction = 50000.0 if is_salaried else 0.0
    taxable = gross

    if regime == "new":
        taxable -= std_deduction
        # new regime allows limited deductions; we keep it simple and ignore most except standard deduction.
        # Rebate u/s 87A up to ₹7,00,000 taxable (after deductions).
        slabs = [
            (0, 300000, 0.00),
            (300000, 600000, 0.05),
            (600000, 900000, 0.10),
            (900000, 1200000, 0.15),
            (1200000, 1500000, 0.20),
            (1500000, float('inf'), 0.30),
        ]
        tax = slab_tax(taxable, slabs)
        # 87A rebate (if taxable income <= 7L): tax becomes zero
        if taxable <= 700000:
            tax = 0.0

    else:
        # Old regime: allow 80C/80D/HRA/others; standard deduction normally not in old regime for non-pensioners
        deduct_total = min(deductions_80C, 150000.0) + min(deductions_80D, 100000.0) + hra_exempt + other_deductions
        taxable = max(0.0, taxable - deduct_total)
        slabs = [
            (0, 250000, 0.00),
            (250000, 500000, 0.05),
            (500000, 1000000, 0.20),
            (1000000, float('inf'), 0.30),
        ]
        tax = slab_tax(taxable, slabs)
        # 87A rebate up to ₹5L taxable
        if taxable <= 500000:
            tax = 0.0

    cess = tax * 0.04
    total = tax + cess
    eff_rate = (total / gross) * 100 if gross > 0 else 0.0

    return {
        "taxable_income": max(0.0, taxable),
        "income_tax": round(tax, 2),
        "cess_4pct": round(cess, 2),
        "total_tax": round(total, 2),
        "effective_rate_pct": round(eff_rate, 2),
        "regime_used": regime,
    }

def slab_tax(value: float, slabs: List[tuple]) -> float:
    tax = 0.0
    for lower, upper, rate in slabs:
        if value > lower:
            taxed_amount = min(value, upper) - lower
            tax += taxed_amount * rate
        else:
            break
    return tax

# =========================
# LLM Orchestration
# =========================

SYSTEM_INSTRUCTION = (
    "You are FinBuddy, a helpful and friendly financial AI assistant specifically for users in India.\n"
    "Crucially, all financial advice, tax information, and currency references MUST be relevant to India and use Indian Rupees (₹).\n"
    "Primary functions available via tools:\n"
    "1) add_transaction(amount, type, category, note, date)\n"
    "2) get_transactions_summary(period)\n"
    "3) set_monthly_budget(category, amount)\n"
    "4) stock_lookup(symbol, period, interval)\n"
    "5) compute_indian_tax(annual_income, regime, deductions_80C, deductions_80D, hra_exempt, other_deductions, is_salaried)\n"
    "After calling a tool, confirm the action in a friendly sentence. Keep responses concise and conversational.\n"
    "When user describes an expense/income in natural language, infer category with Granite categoriser (single feature) before adding."
)

MODEL_NAME = "llama3-8b-8192"

def llm_reply(user_text: str, context_messages: List[Dict[str, str]]) -> str:
    """
    Call Groq LLM for a natural answer. If Groq not available, produce a simple rule-based response.
    """
    # First, attempt internal command routing before asking LLM (so it feels 'live' and dynamic).
    routed = try_route_command(user_text)
    if routed:
        return routed

    # Fall back to LLM for general guidance/conversation
    if groq_client:
        try:
            messages = [{"role": "system", "content": SYSTEM_INSTRUCTION}]
            for m in context_messages[-10:]:  # recent context
                messages.append({"role": m["role"], "content": m["content"]})
            messages.append({"role": "user", "content": user_text})

            resp = groq_client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0.3,
                max_tokens=500,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            return f"Sorry, I couldn't reach the Groq model just now. Here's a quick answer instead:\n\n• I can add expenses/income, show summaries, forecast income, fetch stocks, and compute taxes in ₹.\n\n(Technical detail: {e})"
    else:
        # Minimal fallback
        return (
            "I'm running in fallback mode. You can still:\n"
            "• Add expense/income: e.g., 'expense ₹250 fuel'\n"
            "• Set budget: 'budget food ₹5000'\n"
            "• Summary: 'summary month'\n"
            "• Stock: 'stock TCS.NS 1y'\n"
            "• Tax: 'tax salary 12L new'\n"
        )

# =========================
# Command Routing
# =========================

def parse_amount(text: str) -> Optional[float]:
    """Extract a rupee amount from free text, supporting 'k' and 'L/lakh' shorthand."""
    t = text.replace(",", "").lower()
    # ₹ or rs
    import re
    m = re.search(r"(?:₹|rs\.?\s*)?(\d+(\.\d+)?)(\s*[k]|l|lac|lakh|cr)?", t)
    if not m:
        return None
    base = float(m.group(1))
    suffix = (m.group(3) or "").strip()
    if suffix == "k":
        base *= 1_000
    elif suffix in ("l", "lac", "lakh"):
        base *= 100_000
    elif suffix == "cr":
        base *= 10_000_000
    return base

def try_route_command(user_text: str) -> Optional[str]:
    """
    Lightweight intent/command parser so 'live' actions happen instantly.
    Returns a response string if handled; None to let LLM chat.
    """
    t = user_text.strip().lower()

    # 1) Add expense/income (natural)
    if any(w in t for w in ["add expense", "spent", "expense", "bought", "paid"]) and parse_amount(t) is not None:
        amt = parse_amount(t)
        cat = granite_categorise(user_text)
        note = user_text
        add_transaction(amt, "expense", cat, note)
        msg = f"Added expense {inr(amt)} under **{cat}**."
        # Budget status if exists
        tip = budget_headsup(cat)
        return msg + (f"\n\n{tip}" if tip else "")

    if any(w in t for w in ["add income", "income", "received salary", "credited"]) and parse_amount(t) is not None:
        amt = parse_amount(t)
        cat = "income"
        note = user_text
        add_transaction(amt, "income", cat, note)
        return f"Recorded income of {inr(amt)}. 🎉"

    # 2) Set monthly budget
    if any(w in t for w in ["set budget", "budget "]) and parse_amount(t) is not None:
        import re
        # assume "budget food 5000"
        m = re.search(r"budget\s+([a-zA-Z]+)\s+(.*)", t)
        category = m.group(1) if m else "others"
        amt = parse_amount(t)
        set_monthly_budget(category, amt)
        return f"Monthly budget for **{category}** set to {inr(amt)}."

    # 3) Summary
    if "summary" in t:
        period = "month"
        if "year" in t:
            period = "year"
        return render_summary(period)

    # 4) Visualisations
    if any(w in t for w in ["show chart", "visual", "plot", "graph"]):
        return render_visuals()

    # 5) Income forecast
    if "forecast" in t or "predict income" in t:
        return render_income_forecast()

    # 6) Stock lookup
    if "stock" in t:
        # Try to extract symbol like "stock TCS.NS 1y"
        parts = t.split()
        sym = None
        period = "1y"
        for i, p in enumerate(parts):
            if p == "stock" and i + 1 < len(parts):
                sym = parts[i + 1]
            if p.endswith("m") or p.endswith("y") or p.endswith("d") or p.endswith("wk"):
                period = p
        if sym is None:
            return "Please provide a symbol, e.g., **TCS.NS** or **RELIANCE.NS**. Example: `stock TCS.NS 1y`."
        return render_stock(sym, period)

    # 7) Tax calculator
    if "tax" in t:
        return handle_tax_query(t)

    # Help
    if "help" in t:
        return (
            "**Commands you can try**\n"
            "• Add expense: `Spent ₹250 on petrol`\n"
            "• Add income: `Income ₹50,000 salary`\n"
            "• Set budget: `Budget groceries 5000`\n"
            "• Summary: `summary month` or `summary year`\n"
            "• Visuals: `show chart`\n"
            "• Forecast: `forecast my income`\n"
            "• Stock: `stock TCS.NS 1y`\n"
            "• Tax: `tax salary 12L old 80C 1.5L 80D 25k`"
        )

    return None

def budget_headsup(category: str) -> str:
    """Show remaining budget for category in current month, if budget set."""
    if category not in st.session_state.monthly_budgets:
        return ""
    summary = get_transactions_summary("month")
    spent = summary["by_cat"].get(category, 0.0)
    budget = st.session_state.monthly_budgets[category]
    remaining = budget - spent
    if remaining < 0:
        return f"⚠️ You've overshot your **{category}** budget by {inr(abs(remaining))} this month."
    else:
        used_pct = (spent / budget) * 100 if budget > 0 else 0
        return f"Budget check: {inr(spent)} used of {inr(budget)} (**{used_pct:.1f}%**). Remaining: {inr(remaining)}."

# =========================
# Render Helpers (Charts in-chat)
# =========================

def render_summary(period: str) -> str:
    s = get_transactions_summary(period)
    with st.chat_message("assistant"):
        st.markdown(f"### {('Monthly' if period=='month' else 'Yearly') } Summary")
        cols = st.columns(3)
        with cols[0]:
            st.metric("Total Income", inr(s["total_income"]))
        with cols[1]:
            st.metric("Total Expense", inr(s["total_expense"]))
        with cols[2]:
            net_color = "normal" if s["net"] >= 0 else "inverse"
            st.metric("Net", inr(s["net"]))
        # Pie of expenses by category
        if s["by_cat"]:
            fig = plt.figure()
            labels = list(s["by_cat"].keys())
            values = list(s["by_cat"].values())
            plt.pie(values, labels=labels, autopct="%1.1f%%", startangle=140)
            plt.title("Expense Breakdown by Category")
            st.pyplot(fig, use_container_width=True)
        else:
            st.info("No expenses to visualise yet.")
    return "Here's your summary above."

def render_visuals() -> str:
    df = st.session_state.transactions.copy()
    if df.empty:
        return "No data yet. Add some expenses/income to see charts."
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    with st.chat_message("assistant"):
        st.markdown("### Visualisations")
        # Cumulative income vs expense
        dfi = df.copy()
        dfi["income_cum"] = (dfi["amount"] * (dfi["type"] == "income")).cumsum()
        dfi["expense_cum"] = (dfi["amount"] * (dfi["type"] == "expense")).cumsum()
        fig1 = plt.figure()
        plt.plot(dfi["date"], dfi["income_cum"], label="Income (cum)")
        plt.plot(dfi["date"], dfi["expense_cum"], label="Expense (cum)")
        plt.legend()
        plt.title("Cumulative Income vs Expense")
        plt.xlabel("Date"); plt.ylabel("₹")
        st.pyplot(fig1, use_container_width=True)

        # Monthly expense by category (bar)
        dfm = df[df["type"] == "expense"].copy()
        if not dfm.empty:
            dfm["month"] = dfm["date"].dt.to_period("M").astype(str)
            pivot = dfm.pivot_table(index="month", columns="category", values="amount", aggfunc="sum").fillna(0.0)
            fig2 = plt.figure()
            pivot.plot(kind="bar", stacked=True)
            plt.title("Monthly Expenses by Category")
            plt.xlabel("Month"); plt.ylabel("₹")
            plt.xticks(rotation=45)
            st.pyplot(fig2, use_container_width=True)
        else:
            st.info("No expense data yet for category chart.")
    return "Shown visualisations above."

def render_income_forecast() -> str:
    df = st.session_state.transactions.copy()
    df["date"] = pd.to_datetime(df["date"])
    inc = df[df["type"] == "income"].copy()
    if inc.empty:
        return "I need at least one income entry to forecast. Add an income and try again."
    inc["month"] = inc["date"].dt.to_period("M").astype(str)
    monthly = inc.groupby("month")["amount"].sum().sort_index()
    # Simple approach: use last 6 months average as forecast
    tail = monthly.tail(6) if len(monthly) >= 6 else monthly
    avg = tail.mean()
    # Predict next 12 months as flat avg (could be improved with ARIMA/ETS, but keeping lightweight)
    next_months = pd.period_range(pd.Period(monthly.index[-1]), periods=13, freq="M")[1:]
    forecast = pd.Series([avg]*len(next_months), index=[str(p) for p in next_months])

    with st.chat_message("assistant"):
        st.markdown("### Income Forecast (next 12 months)")
        fig = plt.figure()
        plt.plot(monthly.index, monthly.values, label="Actual")
        plt.plot(forecast.index, forecast.values, linestyle="--", label="Forecast")
        plt.xticks(rotation=45)
        plt.title("Income Trend & Forecast")
        plt.xlabel("Month"); plt.ylabel("₹")
        plt.legend()
        st.pyplot(fig, use_container_width=True)
        st.caption(f"Method: last {len(tail)} months average = {inr(avg)} assumed for the next 12 months.")
    return "Forecast plotted above."

def render_stock(symbol: str, period: str = "1y") -> str:
    data = stock_lookup(symbol, period=period)
    if data["status"] != "ok":
        return f"Couldn't fetch **{symbol}**: {data.get('error','unknown error')}"
    hist = data["hist"]
    if hist is None or hist.empty:
        return f"No price history for **{symbol}** in period `{period}`."
    info = data.get("info", {}) or {}
    with st.chat_message("assistant"):
        name = info.get("longName") or info.get("shortName") or symbol
        st.markdown(f"### {name} ({symbol}) — {period} price")
        fig = plt.figure()
        plt.plot(hist.index, hist["Close"])
        plt.title(f"{symbol} Close Price")
        plt.xlabel("Date"); plt.ylabel("₹ (approx)")
        st.pyplot(fig, use_container_width=True)

        # A few quick stats
        last = hist["Close"].iloc[-1]
        chg = last - hist["Close"].iloc[0]
        pct = (chg / hist["Close"].iloc[0]) * 100 if hist["Close"].iloc[0] else 0
        cols = st.columns(3)
        with cols[0]:
            st.metric("Last Close", inr(last))
        with cols[1]:
            st.metric("Abs Change", inr(chg))
        with cols[2]:
            st.metric("Change %", f"{pct:.2f}%")
        st.caption("Data source: Yahoo Finance (approximate rupee quotes for NSE/BSE tickers like *.NS, *.BO).")
    return "Stock chart & stats shown above."

def handle_tax_query(t: str) -> str:
    """
    Parse simple tax prompts, e.g.:
    'tax salary 12L old 80C 1.5L 80D 25k hra 1.2L'
    """
    amt = parse_amount(t) or 0.0
    regime = "new" if "new" in t else ("old" if "old" in t else "new")
    # Parse 80C / 80D / HRA / other
    def pick(patterns):
        for p in patterns:
            if p in t:
                # grab the number after the token
                after = t.split(p, 1)[1]
                a = parse_amount(after)
                return a or 0.0
        return 0.0

    d80c = pick(["80c", " 80 c"])
    d80d = pick(["80d", " 80 d"])
    hra  = pick(["hra"])
    other = pick(["other", "others", "sec", "deduction"])

    out = compute_indian_tax(
        annual_income=amt,
        regime=regime,
        deductions_80C=d80c,
        deductions_80D=d80d,
        hra_exempt=hra,
        other_deductions=other,
        is_salaried=True,
    )
    with st.chat_message("assistant"):
        st.markdown("### Quick Tax Estimate (FY 2024-25 assumptions)")
        cols = st.columns(2)
        with cols[0]:
            st.metric("Taxable Income", inr(out["taxable_income"]))
            st.metric("Income Tax", inr(out["income_tax"]))
        with cols[1]:
            st.metric("Cess (4%)", inr(out["cess_4pct"]))
            st.metric("Total Tax", inr(out["total_tax"]))
        st.caption(f"Regime: **{out['regime_used'].title()}** — Effective rate: **{out['effective_rate_pct']}%**. This is a simplified estimate; consult a tax professional for final filings.")
        # Tips
        st.markdown("**Tax-saving ideas (generic):**")
        st.markdown(
            "- Use **80C** (up to ₹1.5L): ELSS, EPF/PPF, life insurance premium, principal on home loan.\n"
            "- **80D**: Health insurance premium for self/family/parents.\n"
            "- **NPS (80CCD(1B))**: Additional ₹50k over 80C.\n"
            "- **HRA** (if applicable) under old regime.\n"
            "- Consider **new regime** if you have fewer deductions; otherwise compare both."
        )
    return "Your tax estimate and tips are shown above."

# =========================
# Sidebar: Controls
# =========================

with st.sidebar:
    st.markdown("## 💸 FinBuddy — India")
    st.write("A chat-first finance assistant for Indian users. All amounts in **INR (₹)**.")

    # Quick add (no compulsion for category/note → both optional)
    with st.expander("➕ Quick Add Transaction", expanded=True):
        col1, col2 = st.columns(2)
        ttype = col1.selectbox("Type", ["expense", "income"], index=0)
        amt_q = col2.text_input("Amount (₹)", placeholder="e.g., 250, 1.5k, 2L")
        cat_q = st.selectbox("Category (optional)", ["(auto)"] + INDIAN_CATEGORIES, index=0)
        note_q = st.text_input("Note (optional)", placeholder="e.g., petrol near home")
        date_q = st.date_input("Date", value=date.today())
        if st.button("Add"):
            if amt_q.strip():
                amt_val = parse_amount(amt_q)
                if amt_val is None:
                    st.warning("Please enter a valid amount.")
                else:
                    cat_val = cat_q if cat_q != "(auto)" else granite_categorise(f"{ttype} {note_q}")
                    add_transaction(amt_val, ttype, cat_val, note_q, when=date_q)
                    st.success(f"Added {ttype} {inr(amt_val)} under {cat_val}.")
            else:
                st.warning("Amount is required.")

    with st.expander("🎯 Monthly Budgets", expanded=True):
        col1, col2 = st.columns(2)
        cat_b = col1.selectbox("Category", INDIAN_CATEGORIES, index=0)
        amt_b = col2.text_input("Budget (₹)", placeholder="e.g., 5000")
        if st.button("Set Budget"):
            a = parse_amount(amt_b or "")
            if a is None:
                st.warning("Enter a valid budget amount.")
            else:
                set_monthly_budget(cat_b, a)
                st.success(f"Budget for {cat_b} set to {inr(a)}.")

    with st.expander("📊 Current Month Snapshot", expanded=True):
        s = get_transactions_summary("month")
        st.metric("Income", inr(s["total_income"]))
        st.metric("Expense", inr(s["total_expense"]))
        st.metric("Net", inr(s["net"]))
        if s["by_cat"]:
            fig = plt.figure()
            labels = list(s["by_cat"].keys())
            values = list(s["by_cat"].values())
            plt.pie(values, labels=labels, autopct="%1.1f%%", startangle=140)
            plt.title("This Month: Expense Breakdown")
            st.pyplot(fig, use_container_width=True)

# =========================
# Chat UI
# =========================

# Display history
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.markdown(f'<div class="fin-user">{m["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="fin-assistant">{m["content"]}</div>', unsafe_allow_html=True)

# Input
user_prompt = st.chat_input("Type in natural language: e.g., 'Spent ₹250 on petrol', 'Stock TCS.NS 1y', 'Tax salary 12L new'")
if user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(f'<div class="fin-user">{user_prompt}</div>', unsafe_allow_html=True)

    reply = llm_reply(user_prompt, st.session_state.messages)
    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(f'<div class="fin-assistant">{reply}</div>', unsafe_allow_html=True)

# =========================
# Footer Help (collapsed)
# =========================
with st.expander("❓ Tips & Examples"):
    st.write("""
- **Add expense (auto categorised by Granite):**  
  `Spent ₹250 on petrol`  → category: fuel  
  `Paid ₹1,200 for electricity`  → utilities

- **Add income:**  
  `Income ₹50,000 salary`

- **Set budget:**  
  `Budget groceries 5000`

- **Summary / Visuals / Forecast:**  
  `summary month`, `show chart`, `forecast my income`

- **Stock (NSE/BSE via Yahoo Finance):**  
  `stock TCS.NS 1y`, `stock RELIANCE.NS 6mo`

- **Tax (quick estimate):**  
  `tax salary 12L old 80C 1.5L 80D 25k`  
  _Assumes FY 2024–25 slabs; consult a professional for filings._
""")
