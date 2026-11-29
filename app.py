"""ForgeAI web UI: forge agents, talk to them through the Portal, inspect them in the Observatory.

  streamlit run app.py
"""
from __future__ import annotations

import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DEMOS = ROOT / "demos"
LOGO_SVG = (ROOT / "assets" / "logo.svg").read_text(encoding="utf-8")
IDLE_TIMEOUT_S = 30 * 60

st.set_page_config(page_title="ForgeAI · Agent Multiverse", page_icon=":material/blur_on:", layout="wide")

# hosted deployments pass configuration through st.secrets (never shown in the UI)
try:
    for k in ("GROQ_API_KEY", "ANTHROPIC_API_KEY", "FORGE_PROVIDER", "FORGE_FACTORY_MODEL", "FORGE_AGENT_MODEL", "FORGE_JUDGE_MODEL",
              "FORGE_ADMIN_USER", "FORGE_ADMIN_PASSWORD", "FORGE_DEMO_USER", "FORGE_DEMO_PASSWORD",
              "FORGE_INVITE_CODE", "FORGE_DAILY_BUILDS"):
        if k in st.secrets and not os.getenv(k):
            os.environ[k] = str(st.secrets[k])
except Exception:  # noqa: BLE001 - no secrets file locally
    pass

import secrets  # noqa: E402
import difflib  # noqa: E402

from forge import auth  # noqa: E402
from forge.ledger import STAGES, build_ledger  # noqa: E402

DAILY_BUILDS = int(os.getenv("FORGE_DAILY_BUILDS", "3"))           # per registered user per day
GUEST_ACCESS = os.getenv("FORGE_GUEST_ACCESS", "1") == "1"         # one-click reviewer entry
GUEST_BUILDS_TOTAL = int(os.getenv("FORGE_GUEST_BUILDS", "2"))     # across ALL guests per day (protects the API key)
from forge.config import PROVIDERS, Settings  # noqa: E402
from forge.factory import FactoryConfig, run_factory  # noqa: E402
from forge.generator import choose_retrieval  # noqa: E402
from forge.guard import run_guard  # noqa: E402
from forge.index import HybridIndex  # noqa: E402
from forge.ingest import chunk_all, load_folder  # noqa: E402
from forge.intake import draft_requirements, generate_questions, profile_documents  # noqa: E402
from forge.llm import LLM, Budget, LLMError  # noqa: E402
from forge.report import requirements_markdown  # noqa: E402
from forge.runtime import LANGUAGES, AgentRuntime, load_definition  # noqa: E402
from forge.schemas import Requirements  # noqa: E402
from forge.workspace import MAX_FILES, Workspace, check_upload, purge_guest, purge_stale_guests, safe_filename, slugify  # noqa: E402

# ====================================================================== theme (monochrome, dark/light)
# The primary button uses the SAME neutral graphite in both modes, so it reads clearly on black and on light grey.
_NEUTRAL = {"accent": "#4b4b4f", "accent_hover": "#5d5d62", "accent_border": "#6c6c72", "accent_ink": "#ffffff"}
PALETTES = {
    "dark": {"bg": "#0a0a0a", "surface": "#141414", "surface2": "#1c1c1c", "sidebar": "#101010", "border": "#2b2b2b",
             "ink": "#ececec", "muted": "#9b9b9b", "star": "rgba(255,255,255,.75)", "glow": "rgba(255,255,255,.07)",
             "shadow": "0 6px 22px rgba(0,0,0,.45)", **_NEUTRAL},
    # light mode is layered greys (page < sidebar < cards), never flat white
    "light": {"bg": "#e6e6e3", "surface": "#f4f4f2", "surface2": "#ebebe8", "sidebar": "#d9d9d5", "border": "#c3c3be",
              "ink": "#18181b", "muted": "#58585c", "star": "rgba(0,0,0,.32)", "glow": "rgba(255,255,255,.6)",
              "shadow": "0 1px 2px rgba(0,0,0,.06), 0 6px 18px rgba(0,0,0,.07)", **_NEUTRAL},
}

THEME_CSS = """
<style>
:root { --bg:%(bg)s; --surface:%(surface)s; --surface2:%(surface2)s; --sidebar:%(sidebar)s; --border:%(border)s;
        --ink:%(ink)s; --muted:%(muted)s; --accent:%(accent)s; --accent-hover:%(accent_hover)s;
        --accent-border:%(accent_border)s; --accent-ink:%(accent_ink)s; --star:%(star)s; --glow:%(glow)s; --shadow:%(shadow)s; }
html, body, .stApp, .stMarkdown, label, p, li, h1, h2, h3, h4, h5, input, textarea, button
  { font-family:'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
    font-feature-settings:'cv11','ss01'; -webkit-font-smoothing:antialiased; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .brand, .tb-name { letter-spacing:-0.015em !important; }
code, pre, .tagline { font-family:ui-monospace, 'Cascadia Mono', 'SF Mono', Menlo, Consolas, monospace !important; }
.stApp { background:var(--bg) !important; color:var(--ink); }
[data-testid="stHeader"] { background:transparent !important; height:2.4rem; }
/* hide Streamlit's developer chrome (main menu: Rerun/Settings/Print, deploy button, top colour line, footer)
   but keep the sidebar toggle and the "Running..." status indicator */
#MainMenu, [data-testid="stMainMenu"], [data-testid="stToolbarActions"], [data-testid="stAppDeployButton"],
.stDeployButton, [data-testid="stDecoration"], footer { display:none !important; visibility:hidden !important; }
[data-testid="stToolbar"] { right:0.5rem; }
.block-container { padding-top:2.6rem !important; padding-bottom:2rem !important; }
.topbar { display:flex; align-items:center; justify-content:space-between; gap:12px; padding:4px 2px 10px;
  border-bottom:1px solid var(--border); margin-bottom:10px; }
.tb-brand { display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
.tb-logo { width:34px; height:34px; color:var(--ink); }
.tb-logo svg { width:100%%; height:100%%; color:var(--ink) !important; }
.tb-name { font-size:1.35rem; font-weight:700; letter-spacing:.03em; color:var(--ink); }
.tb-tag { font-family:ui-monospace, 'Cascadia Mono', 'SF Mono', Menlo, Consolas, monospace; font-size:.68rem; letter-spacing:.35em; color:var(--muted);
  padding-left:10px; border-left:1px solid var(--border); }
.notice { display:flex; align-items:center; gap:8px; flex-wrap:wrap; font-size:.82rem; color:var(--muted);
  background:var(--surface); border:1px solid var(--border); border-radius:10px; padding:7px 12px; margin:0 0 6px; }
.notice b { color:var(--ink); }
.notice .k { font-family:ui-monospace, 'Cascadia Mono', 'SF Mono', Menlo, Consolas, monospace; font-size:.68rem; letter-spacing:.12em; text-transform:uppercase;
  color:var(--ink); border:1px solid var(--border); border-radius:6px; padding:1px 6px; }
section[data-testid="stSidebar"] { background:var(--sidebar) !important; border-right:1px solid var(--border); }
section[data-testid="stSidebar"] .stButton>button { background:var(--surface) !important; }
.profile { background:var(--surface); border:1px solid var(--border); border-radius:16px; padding:18px 14px 14px;
  text-align:center; box-shadow:var(--shadow); margin-bottom:10px; }
.avatar { width:58px; height:58px; border-radius:50%%; margin:0 auto 8px; display:flex; align-items:center;
  justify-content:center; font-weight:700; font-size:1.35rem; color:var(--surface); background:var(--ink);
  box-shadow:0 0 0 4px var(--surface), 0 0 0 5px var(--border); }
.profile .name { font-size:1.08rem; font-weight:700; color:var(--ink); }
.profile .since { font-size:.72rem; color:var(--muted); margin-top:2px; }
.stats { display:grid; grid-template-columns:repeat(3,1fr); gap:6px; margin-top:12px; }
.stats div { background:var(--surface2); border:1px solid var(--border); border-radius:10px; padding:6px 2px; }
.stats b { display:block; font-size:1.05rem; color:var(--ink); }
.stats span { font-size:.64rem; color:var(--muted); text-transform:uppercase; letter-spacing:.06em; }
.quota { margin-top:10px; text-align:left; font-size:.7rem; color:var(--muted); }
.quota .bar { height:6px; background:var(--surface2); border:1px solid var(--border); border-radius:99px; overflow:hidden; margin-top:4px; }
.quota .bar i { display:block; height:100%%; background:var(--ink); opacity:.75; }
.side-label { font-size:.66rem; letter-spacing:.14em; text-transform:uppercase; color:var(--muted); margin:14px 2px 6px; }
.stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
[data-testid="stWidgetLabel"] *, [data-testid="stMarkdownContainer"] * { color:var(--ink); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *, .stApp small { color:var(--muted) !important; }
.stTextInput input, .stTextArea textarea, .stNumberInput input, [data-baseweb="select"] > div,
[data-testid="stChatInput"] textarea, [data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="base-input"]
  { background:var(--surface2) !important; color:var(--ink) !important; border-color:var(--border) !important; }
[data-baseweb="select"] * { color:var(--ink) !important; }
[data-testid="stChatInput"] { background:var(--surface2) !important; border:1px solid var(--border) !important; }
[data-testid="stFileUploaderDropzone"] { background:var(--surface2) !important; border:1px dashed var(--border) !important; }
[data-testid="stFileUploaderDropzone"] * { color:var(--muted) !important; }
[data-baseweb="popover"] li, [data-baseweb="menu"], [data-baseweb="popover"] ul { background:var(--surface) !important; color:var(--ink) !important; }
.stButton>button, [data-testid="stFormSubmitButton"] button, [data-testid="stBaseButton-secondary"]
  { background:var(--surface) !important; color:var(--ink) !important; border:1px solid var(--border) !important; border-radius:10px; }
.stButton>button:hover, [data-testid="stFormSubmitButton"] button:hover { border-color:var(--ink) !important; }
.stButton>button[kind="primary"], [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"]
  { background:var(--accent) !important; color:var(--accent-ink) !important; border:1px solid var(--accent-border) !important;
    font-weight:700; box-shadow:var(--shadow); }
.stButton>button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover
  { background:var(--accent-hover) !important; }
.stButton>button[kind="primary"] *, [data-testid="stBaseButton-primary"] *, [data-testid="stBaseButton-primaryFormSubmit"] *
  { color:var(--accent-ink) !important; }
.stTabs [data-baseweb="tab-list"] { border-bottom:1px solid var(--border); gap:6px; }
.stTabs [data-baseweb="tab"] p { font-size:1rem; color:var(--muted) !important; }
.stTabs [aria-selected="true"] p { color:var(--ink) !important; font-weight:600; }
.stTabs [data-baseweb="tab-highlight"] { background:var(--ink) !important; }
[data-testid="stExpander"] details { background:var(--surface) !important; border:1px solid var(--border) !important; border-radius:12px; }
[data-testid="stChatMessage"] { background:var(--surface) !important; border:1px solid var(--border); border-radius:14px; }
pre, code, [data-testid="stCode"] pre { background:var(--surface2) !important; color:var(--ink) !important; }
div[data-testid="stMetric"] { background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:10px 14px; }
div[data-testid="stMetric"] * { color:var(--ink) !important; }
[data-testid="stAlert"] { background:var(--surface2) !important; border:1px solid var(--border); }
.hero { text-align:center; padding:6px 0 2px; color:var(--ink); }
.hero .logo { display:inline-block; color:var(--ink); }
.hero .logo svg { width:100%%; height:100%%; color:var(--ink) !important; }
.brand { font-weight:700; letter-spacing:.04em; margin:2px 0 0; color:var(--ink); }
.tagline { letter-spacing:.5em; font-size:.74rem; color:var(--muted); margin-top:4px; }
.card { background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:14px 16px; margin-bottom:12px;
  box-shadow:var(--shadow); }
.step, div[data-testid="stMetric"], [data-testid="stExpander"] details, [data-testid="stChatMessage"] { box-shadow:var(--shadow); }
.card h4 { margin:0 0 4px; font-size:1.02rem; color:var(--ink); }
.pill { display:inline-block; font-size:.72rem; padding:2px 9px; border-radius:999px; margin:4px 4px 0 0;
  border:1px solid var(--border); color:var(--ink); background:var(--surface2); }
.pill.ok { border-color:var(--ink); }
.pill.warn { border-style:dashed; }
.muted { color:var(--muted) !important; font-size:.86rem; }
.pipeline { display:flex; flex-wrap:wrap; gap:8px; margin:6px 0 18px; }
.step { flex:1 1 110px; background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:10px 12px; }
.step b { display:block; font-size:.9rem; color:var(--ink); }
.step span { font-size:.74rem; color:var(--muted); }
.step i { font-style:normal; font-family:ui-monospace, 'Cascadia Mono', 'SF Mono', Menlo, Consolas, monospace; font-size:.7rem; color:var(--muted); }
.footer { text-align:center; color:var(--muted); font-size:.75rem; margin-top:28px; letter-spacing:.08em; }
</style>
"""


def inject_theme(mode: str) -> None:
    st.markdown(THEME_CSS % PALETTES[mode], unsafe_allow_html=True)


def topbar(user: dict) -> None:
    """Compact one-line brand bar for every page after login (the big hero is only on the login screen)."""
    role = "reviewer" if user["role"] == "guest" else user["role"]
    html(f"""<div class="topbar">
        <div class="tb-brand"><div class="tb-logo">{LOGO_SVG}</div>
          <span class="tb-name">ForgeAI</span><span class="tb-tag">BUILD AN AI ASSISTANT FROM YOUR DOCUMENTS</span></div>
        <div class="tb-user"><span class="pill">{esc(role)}</span></div>
      </div>""")


def hero(small: bool = False) -> None:
    size = 56 if small else 96
    html(f"""<div class="hero"><div class="logo" style="width:{size}px;height:{size}px">{LOGO_SVG}</div>
        <div class="brand" style="font-size:{'1.45rem' if small else '2.5rem'}">ForgeAI</div>
        <div class="tagline">BUILD AN AI ASSISTANT FROM YOUR DOCUMENTS</div></div>""")


HOW_IT_WORKS = [("Build", "Describe the assistant you want and upload its documents. ForgeAI builds it and tests it for you."),
                ("Chat", "Ask your assistant questions. It answers only from your documents and shows its sources."),
                ("Results", "See how well it scored on the tests, what still fails, and what was fixed.")]


def how_it_works() -> None:
    """Plain three-step guide shown on the login page and at the top of the app."""
    steps = "".join(f'<div class="step"><i>STEP {i + 1}</i><b>{a}</b><span>{b}</span></div>'
                    for i, (a, b) in enumerate(HOW_IT_WORKS))
    st.markdown(f'<div class="pipeline">{steps}</div>', unsafe_allow_html=True)


def step_heading(n: int, total: int, title: str, hint: str = "") -> None:
    st.markdown(f"##### Step {n} of {total}: {title}")
    if hint:
        st.caption(hint)


def theme_switch() -> None:
    """Light/dark switch. Its value lives in session_state, so it survives reruns and is applied before rendering."""
    st.toggle("Light mode", key="light_mode")


def current_theme() -> str:
    return "light" if st.session_state.get("light_mode") else "dark"


def card(title: str, body: str, pills: list[tuple[str, str]] = ()) -> None:
    p = "".join(f'<span class="pill {cls}">{txt}</span>' for txt, cls in pills)
    st.markdown(f'<div class="card"><h4>{title}</h4><div class="muted">{body}</div>{p}</div>', unsafe_allow_html=True)


def esc(s: str) -> str:
    return (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ====================================================================== landing (login page)
LANDING_CSS = """
<style>
.login-intro { text-align:center; color:var(--muted); font-size:.95rem; margin:-4px 0 14px; line-height:1.5; }
.login-note { text-align:center; color:var(--muted); font-size:.78rem; margin:6px 0 14px; }
[data-testid="stForm"] { background:var(--surface); border:1px solid var(--border) !important; border-radius:14px;
  box-shadow:var(--shadow); }
.landing { max-width:960px; margin:40px auto 10px; }
.landing h3 { text-align:center; margin:0 0 14px; }
</style>
"""


def html(block: str) -> None:
    """Render raw HTML. Lines are de-indented and blank lines removed first: Markdown treats lines indented by
    4+ spaces as a code block, and a blank line ends an HTML block, so either would show the HTML as text."""
    st.markdown("\n".join(line.strip() for line in block.splitlines() if line.strip()), unsafe_allow_html=True)


def landing_features() -> None:
    html(LANDING_CSS)
    st.markdown('<div class="landing"><h3>How it works</h3></div>', unsafe_allow_html=True)
    _, mid, _ = st.columns([0.15, 1, 0.15])
    with mid:
        how_it_works()
        st.caption("Behind the scenes, ForgeAI checks your documents actually cover what you asked for, writes 20+ test "
                   "questions from them, grades the answers, and fixes weak spots automatically. Topics your documents "
                   "don't cover are politely refused instead of made up.")


# ====================================================================== auth gate
def login_screen() -> None:
    auth.bootstrap_admin()
    purge_stale_guests()
    # login page only: pull everything up (the app pages keep the normal top padding)
    html('<style>.block-container { padding-top:0.6rem !important; } .hero { padding-top:0 !important; }'
         '.hero .brand { margin-top:0 !important; }</style>')
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        hero()
        st.markdown('<div class="login-intro">Describe the assistant you need, upload your documents, '
                    'and get a tested assistant that answers from them.</div>', unsafe_allow_html=True)
        if GUEST_ACCESS:
            if st.button("Try it now · no sign-up needed", type="primary", icon=":material/arrow_forward:",
                         width="stretch"):
                guest = {"username": f"guest_{secrets.token_hex(3)}", "role": "guest"}
                st.session_state.user = guest
                st.session_state.last_active = time.time()
                Workspace(guest["username"]).log("login", mode="reviewer")
                st.rerun()
            st.markdown('<div class="login-note">Includes ready-made example assistants and one build of your own · '
                        'your data is private and cleared when you leave</div>', unsafe_allow_html=True)
        t_login, t_signup = st.tabs(["Log in", "Request access"])
        with t_login:
            with st.form("login"):
                u = st.text_input("Username")
                p = st.text_input("Password", type="password")
                if st.form_submit_button("Log in", type="primary", width="stretch"):
                    try:
                        user = auth.authenticate(u, p)
                        st.session_state.user = user
                        st.session_state.last_active = time.time()
                        Workspace(user["username"]).log("login")
                        st.rerun()
                    except auth.AuthError as e:
                        st.error(str(e))
        with t_signup:
            if not os.getenv("FORGE_INVITE_CODE"):
                st.info("Sign-up is invite-only and currently closed. Ask the administrator for an account.")
            else:
                with st.form("signup"):
                    u = st.text_input("Choose a username", help="3-24 lowercase letters, digits or _")
                    p = st.text_input("Password", type="password", help="10+ characters, letters and numbers")
                    p2 = st.text_input("Repeat password", type="password")
                    code = st.text_input("Invite code", type="password")
                    if st.form_submit_button("Create account", width="stretch"):
                        if p != p2:
                            st.error("Passwords do not match")
                        else:
                            try:
                                st.session_state.user = auth.signup(u, p, code)
                                st.session_state.last_active = time.time()
                                st.rerun()
                            except auth.AuthError as e:
                                st.error(str(e))
    landing_features()


def clear_session() -> None:
    """Log out: wipe everything except the visual theme preference."""
    light = st.session_state.get("light_mode", False)
    st.session_state.clear()
    st.session_state.light_mode = light


def require_login() -> dict | None:
    user = st.session_state.get("user")
    if user and time.time() - st.session_state.get("last_active", 0) > IDLE_TIMEOUT_S:
        clear_session()
        st.warning("Session expired after 30 minutes of inactivity. Please log in again.")
        user = None
    if not user:
        login_screen()
        return None
    st.session_state.last_active = time.time()
    return user


# ====================================================================== sidebar
def sidebar(user: dict, ws: Workspace) -> Settings:
    with st.sidebar:
        name = user["username"]
        initials = "".join(p[0] for p in name.replace("_", " ").split()[:2]).upper() or name[:1].upper()
        if user["role"] == "guest":
            initials, since = "RV", "reviewer session"
        else:
            created = next((u["created"] for u in auth.list_users() if u["username"] == name), None)
            since = "member since " + (datetime.fromtimestamp(created).strftime("%b %Y") if created else "-")
        q = quota_status(user, ws)
        pct = 0 if q["limit"] is None else min(100, int(100 * q["used"] / max(1, q["limit"])))
        quota_txt = q["label"]
        html(f"""<div class="profile">
            <div class="avatar">{esc(initials)}</div>
            <div class="name">{esc(name)}</div>
            <span class="pill {'ok' if user['role'] == 'admin' else ''}">{esc(user['role'])}</span>
            <div class="since">{since}</div>
            <div class="stats">
              <div><b>{len(ws.my_runs())}</b><span>mine</span></div>
              <div><b>{len(ws.chats())}</b><span>chats</span></div>
              <div><b>{len(ws.showcase_runs())}</b><span>examples</span></div>
            </div>
            <div class="quota">Builds · {quota_txt}<div class="bar"><i style="width:{pct}%"></i></div></div>
          </div>""")
        if st.button("Log out", icon=":material/logout:", width="stretch"):
            ws.log("logout")
            purge_guest(user["username"])
            clear_session()
            st.rerun()
        st.markdown('<div class="side-label">Appearance</div>', unsafe_allow_html=True)
        theme_switch()
        if st.button("Take the tour", icon=":material/explore:", width="stretch", key="tour_restart"):
            st.session_state.tour_step = 0
            st.rerun()
        st.markdown('<div class="side-label">Settings (optional)</div>', unsafe_allow_html=True)
        provider = os.getenv("FORGE_PROVIDER", "groq")
        s = Settings(provider=provider)
        with st.expander("AI models & API key", icon=":material/tune:"):
            st.caption("You don't need to change anything here. It works out of the box.")
            if user["role"] == "admin":
                provider = st.selectbox("Provider", list(PROVIDERS), index=list(PROVIDERS).index(provider))
                s = Settings(provider=provider)
                s.factory_model = st.text_input("Factory model", s.factory_model)
                s.agent_model = st.text_input("Agent model", s.agent_model)
                s.judge_model = st.text_input("Judge model", s.judge_model)
            else:
                st.caption(f"factory `{s.factory_model}`\n\nagent `{s.agent_model}`\n\njudge `{s.judge_model}`")
            own = st.text_input("Use my own API key (kept in this session only)", type="password")
            if own:
                s.api_key = own
            st.caption("Server keys are never displayed or logged.")
        st.caption(":material/lock: Your assistants and chats are private to you. "
                   "You are logged out after 30 minutes of inactivity.")
    return s


def builds_today(ws: Workspace) -> int:
    """Builds started in the last 24h, minus those that failed: a build stopped by the AI service (rate limit,
    quota, outage) produced nothing and must not use up anyone's free build."""
    cutoff = time.time() - 86400
    recent = [a["event"] for a in ws.activity(500) if a["t"] > cutoff]
    return max(0, recent.count("build") - recent.count("build_failed"))


def guest_builds_today() -> int:
    """Builds by ALL reviewer sessions in the last 24h (a shared cap, so new sessions cannot reset it)."""
    root = auth.DATA_DIR / "workspaces"
    if not root.exists():
        return 0
    return sum(builds_today(Workspace(p.name)) for p in root.glob("guest_*") if p.is_dir())


def quota_status(user: dict, ws: Workspace) -> dict:
    used = builds_today(ws)
    if user["role"] == "admin":
        return {"used": used, "limit": None, "ok": True, "label": f"{used} today · unlimited (admin)"}
    if user["role"] == "guest":
        shared = guest_builds_today()
        ok = used < 1 and shared < GUEST_BUILDS_TOTAL
        why = "" if ok else (" · already used" if used >= 1 else " · today's limit for visitors is reached, try tomorrow")
        return {"used": used, "limit": 1, "ok": ok, "label": f"{used} of 1 free build{why}"}
    return {"used": used, "limit": DAILY_BUILDS, "ok": used < DAILY_BUILDS, "label": f"{used} of {DAILY_BUILDS} builds today"}


# ====================================================================== 🔥 Forge
def pretty(name: str) -> str:
    return name.replace("_", " ").title()


def forge_tab(user: dict, ws: Workspace, settings: Settings) -> None:
    st.markdown("#### Build a new assistant")
    st.caption("Tell us what the assistant should do and give it the documents it should know. "
               "ForgeAI builds it, tests it, and improves it automatically.")
    ss = st.session_state
    ss.setdefault("stage", "input")
    q = quota_status(user, ws)
    quota_ok = q["ok"]
    if not quota_ok:
        st.info(f"You can't build right now ({q['label']}). You can still chat with the example assistants "
                "in the **Chat** tab.", icon=":material/info:")

    step_heading(1, 3, "Describe your assistant and add documents")
    demos = {p.name: p for p in DEMOS.iterdir() if (p / "brief.txt").exists()} if DEMOS.exists() else {}
    example_labels = {f"Use an example: {pretty(d)}": d for d in demos}
    source = st.radio("Where do the documents come from?", ["Upload my own documents", *example_labels],
                      horizontal=True, help="New here? Pick an example to see how it works without preparing anything.")
    if source in example_labels:
        demo = demos[example_labels[source]]
        name = st.text_input("Assistant name", f"{demo.name}_mine")
        brief = st.text_area("What should the assistant do?", (demo / "brief.txt").read_text(encoding="utf-8"), height=140)
        docs_dir = demo / "docs"
        st.caption("Example documents: " + ", ".join(p.name for p in docs_dir.iterdir()))
    else:
        name = st.text_input("Assistant name", "my_agent", help="A short name to find it later, e.g. hr_helper.")
        brief = st.text_area("What should the assistant do? (one paragraph)", height=140,
                             placeholder="Example: I need an assistant that answers employee questions about leave, "
                                         "travel and expense policies, using our HR handbook.")
        files = st.file_uploader(f"Upload documents (PDF, Word, TXT, Markdown, CSV, JSON or HTML · up to 10 MB each, "
                                 f"max {MAX_FILES} files)", accept_multiple_files=True)
        docs_dir = ws.upload_dir(name)
        if files:
            errs = [e for f in files if (e := check_upload(f.name, f.size))]
            if len(files) > MAX_FILES:
                errs.append(f"too many files (max {MAX_FILES})")
            if errs:
                for e in errs:
                    st.error(e)
                return
            if docs_dir.exists():
                shutil.rmtree(docs_dir)
            docs_dir.mkdir(parents=True)
            for f in files:
                (docs_dir / safe_filename(f.name)).write_bytes(f.getbuffer())

    language = st.selectbox("Reply language", list(LANGUAGES), index=0,
                            help="'auto' means the assistant replies in whatever language the user writes in. "
                                 "Documents in Hindi, Tamil, Bengali, Telugu and other scripts are handled automatically.")
    with st.expander("Advanced options (you can leave these as they are)", icon=":material/tune:"):
        unattended = st.toggle("Skip the questions step", value=False,
                               help="ForgeAI answers its own clarifying questions with sensible defaults.")
        tournament = st.toggle("Try 3 different instruction styles and keep the best", value=False,
                               help="Slower, sometimes better.")
        max_iters = st.slider("Rounds of automatic improvement", 0, 3, 3,
                              help="After testing, ForgeAI tries to fix failed answers. Each round is one attempt.")
        max_budget = 400_000 if user["role"] == "guest" else 2_000_000
        budget_tokens = st.number_input("Maximum AI usage (tokens)", 50_000, max_budget, min(400_000, max_budget),
                                        step=50_000, help="A cap on how much AI processing one build may use.")

    with st.expander("Progress details (technical log)", icon=":material/receipt_long:"):
        log_box = st.empty()
    logs: list[str] = ss.setdefault("logs", [])

    def log(msg: str) -> None:
        logs.append(str(msg))
        log_box.code("\n".join(logs[-30:]), language="text")

    if not brief.strip():
        st.caption("Describe what the assistant should do to continue.")
    if st.button("Next: read my documents", type="primary", icon=":material/arrow_forward:",
                 disabled=not brief.strip() or not quota_ok):
        if not docs_dir.exists() or not any(docs_dir.iterdir()):
            st.error("Please upload at least one document first.")
            return
        logs.clear()
        with st.spinner("Reading your documents and preparing a few questions…"):
            llm = LLM(settings, Budget())
            docs = load_folder(docs_dir, warn=log)
            log("[intake] profiling documents")
            profiles = profile_documents(docs, llm, log)
            log("[intake] generating clarifying questions")
            ss.update(stage="draft" if unattended else "questions", profiles=profiles,
                      questions=generate_questions(brief, profiles, llm), brief=brief, docs_dir=str(docs_dir), run_name=name)

    if ss.stage in ("questions", "draft") and ss.get("questions") is not None:
        go = ss.stage == "draft"
        if ss.stage == "questions":
            st.divider()
            step_heading(2, 3, "Answer a few questions",
                         "These help ForgeAI understand what you want. Each one already has a suggested answer, "
                         "so you can change only what's wrong or leave them all as they are.")
            for i, q in enumerate(ss.questions):
                ans = st.text_input(f"{i + 1}. {q.question}", q.answer, help=q.why, key=f"q{i}")
                if ans != q.answer:
                    q.answer, q.source = ans, "requester"
            go = st.button("Next: review the plan", type="primary", icon=":material/arrow_forward:")
        if go:
            with st.spinner("Writing the plan and checking your documents cover it…"):
                llm = LLM(settings, Budget())
                docs = load_folder(ss.docs_dir, warn=log)
                log("[intake] drafting requirements")
                req = draft_requirements(ss.brief, ss.profiles, ss.questions, llm)
                rcfg = choose_retrieval(docs, language)
                req = run_guard(req, HybridIndex(chunk_all(docs, rcfg), rcfg.embedder), llm, log)
            ss.update(stage="checkpoint", req=req)
            st.rerun()

    if ss.stage == "checkpoint":
        req: Requirements = ss.req
        st.divider()
        step_heading(3, 3, "Review the plan and build",
                     "This is what your assistant will do. If it looks right, click Build.")
        if req.groundability_flags:
            st.markdown("**Heads up:** your documents don't seem to cover these topics, so the assistant will "
                        "politely decline questions about them:")
            for f in req.groundability_flags:
                st.warning(f)
        with st.container(border=True):
            st.markdown(requirements_markdown(req))
        original = req.model_dump_json(indent=2)
        with st.expander("For experts: edit the plan directly"):
            edited = st.text_area("Plan (JSON format)", original, height=260)
        if st.button("Build my assistant", type="primary", icon=":material/construction:"):
            try:
                req = Requirements.model_validate_json(edited)
            except Exception as e:  # noqa: BLE001
                st.error(f"The edited plan has a formatting mistake: {e}")
                return
            req.approval = f"approved by {user['username']} (web checkpoint)" + (" after edits" if edited != original else "")
            out = ws.run_dir(ss.run_name)
            ws.log("build", agent=out.name)
            cfg = FactoryConfig(brief=ss.brief, docs_dir=Path(ss.docs_dir), out_dir=out, requirements=req,
                                max_iters=max_iters, budget_tokens=int(budget_tokens), tournament=tournament, language=language,
                                settings=settings, log=log)
            with st.status("Building, testing and improving your assistant. This usually takes a few minutes, "
                           "please keep this page open.", expanded=True):
                t0 = time.time()
                try:
                    res = run_factory(cfg)
                except Exception as e:  # noqa: BLE001
                    ws.log("build_failed", agent=out.name, error=str(e)[:200])
                    # never leave a half-built assistant (or a stale scorecard of the same name) in the list
                    shutil.rmtree(out, ignore_errors=True)
                    if "busy right now" in str(e):
                        st.error("The free AI service was too busy (too many requests per minute), so the build was "
                                 "stopped before it could produce misleading test scores. Wait a minute and press "
                                 "Build again. Nothing was saved.", icon=":material/hourglass_top:")
                        st.caption(str(e)[:300])
                    elif "Daily token limit" in str(e):
                        st.error("The free AI service has used up its quota for now, so the build was stopped "
                                 "before it could produce misleading test scores. Please try again later "
                                 "(capacity comes back gradually, fully within a day). Nothing was saved.",
                                 icon=":material/hourglass_top:")
                        st.caption(str(e)[:300])
                    else:
                        st.error(f"Something went wrong while building: {e}")
                    return
            f = res["final"]
            ws.log("build_done", agent=out.name, score=f["overall"], passed=f["passed"], n=f["n"])
            st.success(f"Done! **{out.name}** is ready (built in {(time.time() - t0) / 60:.1f} min). It answered "
                       f"{f['passed']} of {f['n']} test questions correctly ({f['overall']:.0%}). "
                       f"Go to the **Chat** tab to talk to it, or **Results** for details.", icon=":material/check_circle:")
            ss.portal_agent = agent_label(out, mine=True)
            ss.stage = "input"


# ====================================================================== shared: agent picker
def agent_label(run: Path, mine: bool) -> str:
    return f"{run.name} (mine)" if mine else f"{pretty(run.name)} (example)"


def agent_options(ws: Workspace) -> dict[str, Path]:
    opts = {agent_label(p, True): p for p in ws.my_runs()}
    opts.update({agent_label(p, False): p for p in ws.showcase_runs()})
    return opts


def pick_agent(ws: Workspace, key: str, col=st) -> Path | None:
    """Shared 'which assistant?' dropdown. Defaults to the one last opened anywhere in the app."""
    opts = agent_options(ws)
    if not opts:
        st.info("No assistants yet. Build one in the **Build** tab.")
        return None
    ss = st.session_state
    # one selection shared by Chat and Results: picking an assistant in either tab (or History) updates both
    if ss.get("portal_agent") in opts:
        ss[key] = ss.portal_agent
    elif ss.get(key) not in opts:
        ss[key] = next(iter(opts))

    def remember() -> None:
        ss.portal_agent = ss[key]

    label = col.selectbox("Assistant", list(opts), key=key, on_change=remember)
    run = opts[label]
    if not ws.can_read(run):
        st.error("Access denied")
        return None
    return run


def run_summary(run: Path) -> dict:
    sc_path = run / "scorecard.json"
    out = {"score": None, "n": None, "tools": [], "name": run.name}
    try:
        defn = load_definition(run / "agent.yaml")
        out.update(name=defn.name, tools=defn.tools, version=defn.version)
        if sc_path.exists():
            sc = json.loads(sc_path.read_text(encoding="utf-8"))
            best = sc["iterations"][sc["best_iteration"]]
            out.update(score=best["overall"], passed=best["passed"], n=best["n"], holdout=best["holdout"])
    except Exception:  # noqa: BLE001
        pass
    return out


# ====================================================================== Chat
def sources_box(meta: dict, key: str) -> None:
    """Readable sources under an answer; the raw trace stays available for the curious."""
    cites, tools = meta.get("citations") or [], meta.get("tool_calls") or []
    with st.expander(f"Sources ({len(cites)})" if cites else "Sources", icon=":material/menu_book:"):
        if cites:
            for c in cites:
                st.markdown(f"- {esc(c if isinstance(c, str) else json.dumps(c, ensure_ascii=False))}")
        else:
            st.caption("No document was cited for this answer.")
        if tools:
            st.caption(f"Tools used: {', '.join(str(t.get('name', t)) if isinstance(t, dict) else str(t) for t in tools)}")
        if st.toggle("Show technical details", key=f"tech_{key}"):
            st.json(meta)


def portal_tab(ws: Workspace, settings: Settings) -> None:
    st.markdown("#### Chat with an assistant")
    st.caption("Pick an assistant and ask it anything about its documents. Every answer shows the sources it used.")
    ss = st.session_state
    a_col, l_col = st.columns([3, 1])
    run = pick_agent(ws, "chat_agent", a_col)
    if run is None:
        return
    language = l_col.selectbox("Reply language", list(LANGUAGES), index=0, key="portal_lang",
                               help="'auto' means it replies in the language you write in.")
    defn = load_definition(run / "agent.yaml")
    info = run_summary(run)
    card(esc(defn.name), esc(defn.description[:220]),
         [(f"test score {info['score']:.0%}" if info["score"] is not None else "not tested yet", "ok")])

    if ss.get("chat_run") != str(run) or "chat_id" not in ss:
        ss.chat_run, ss.chat_id = str(run), None
    chat = ws.load_chat(ss.chat_id) if ss.chat_id else None
    msgs = chat["messages"] if chat else []
    c1, c2 = st.columns([1, 4])
    if msgs and c1.button("Start a new chat", icon=":material/add:"):
        ss.chat_id = None
        st.rerun()
    c2.caption("Chats are saved automatically. Find them later in **History**.")
    if not msgs:
        st.caption("Not sure what to ask? Try a question you'd normally look up in these documents.")
    for i, m in enumerate(msgs):
        with st.chat_message(m["role"], avatar=":material/person:" if m["role"] == "user" else ":material/smart_toy:"):
            st.markdown(m["content"])
            if m.get("meta"):
                sources_box(m["meta"], f"{ss.chat_id}_{i}")
    q = st.chat_input(f"Ask {defn.name} a question…")
    if q:
        if ss.chat_id is None:
            ss.chat_id = ws.new_chat(run)
            ws.log("chat_start", agent=run.name, chat=ss.chat_id)
            chat = ws.load_chat(ss.chat_id)
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(q)
        s = Settings(provider=settings.provider, api_key=settings.api_key, factory_model=settings.factory_model,
                     agent_model=settings.agent_model, judge_model=settings.judge_model)
        s.cache = False
        rt = AgentRuntime(defn, run / "knowledge", LLM(s, Budget(max_tokens=10**9, max_seconds=10**9)))
        with st.spinner("Searching the documents…"):
            resp = rt.ask(q[:2000], [{"role": m["role"], "content": m["content"]} for m in msgs], language=language)
        if resp.error:
            st.warning(resp.error if ("Daily token limit" in resp.error or "busy right now" in resp.error) else
                       f"The AI service could not be reached. Please try again in a moment. ({resp.error[:200]})",
                       icon=":material/hourglass_top:")
            return
        tag = (" _(not covered by the documents)_" if resp.refused
               else " _(asking you to clarify)_" if resp.needs_clarification else "")
        meta = {"citations": resp.citations, "tool_calls": resp.tool_calls,
                "retrieved": [f"{h.chunk.id} (sim {h.dense:.2f})" for h in resp.retrieved],
                "contract_valid": resp.contract_valid}
        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            st.markdown(resp.answer + tag)
            sources_box(meta, f"{ss.chat_id}_{len(msgs) + 1}")
        chat["messages"] += [{"role": "user", "content": q[:2000], "t": int(time.time())},
                             {"role": "assistant", "content": resp.answer + tag, "meta": meta, "t": int(time.time())}]
        ws.save_chat(ss.chat_id, chat)


# ====================================================================== 🔭 Observatory (reports)
def results_tab(ws: Workspace) -> None:
    st.markdown("#### Results: how good is this assistant?")
    st.caption("Before you use an assistant, ForgeAI tests it with questions written from its own documents. "
               "Here is how it did.")
    run = pick_agent(ws, "results_agent")
    if run is None:
        return
    sc = json.loads((run / "scorecard.json").read_text(encoding="utf-8")) if (run / "scorecard.json").exists() else None
    if sc:
        best = sc["iterations"][sc["best_iteration"]]
        base = sc["iterations"][0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Test questions answered correctly", f"{best['passed']} of {best['n']}  ({best['overall']:.0%})",
                  f"{best['overall'] - base['overall']:+.0%} after automatic fixes",
                  help="Share of generated test questions the assistant got right.")
        c2.metric("Score on hidden questions", f"{best['holdout']:.0%}",
                  help="Questions kept aside and never used while improving the assistant. If this is close to the "
                       "main score, the assistant is genuinely good, not just tuned to the test.")
        c3.metric("Likely true range", f"{best['ci95'][0]:.0%} – {best['ci95'][1]:.0%}",
                  help="With a limited number of test questions, the real accuracy probably lies in this range "
                       "(95% confidence interval).")
    else:
        st.info("This assistant hasn't been tested yet.")
    t1, t2, t3, t4, t5 = st.tabs(["Test questions", "What was improved", "Safety checks", "Full report", "Technical details"])
    with t1:
        if (run / "results_final.json").exists():
            res = json.loads((run / "results_final.json").read_text(encoding="utf-8"))
            only_fail = st.toggle("Show only questions it got wrong", value=False, key=f"fails_{run.name}")
            rows = [{"result": "✅ correct" if r["passed"] else "❌ wrong", "question": r["question"],
                     "assistant's answer": r["answer"][:200], "type": r["category"],
                     "why it failed": r["failure_category"] or ""} for r in res if not (only_fail and r["passed"])]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        else:
            st.caption("No test results for this assistant.")
    with t2:
        st.caption("After the first test, ForgeAI looks at each wrong answer and tries a targeted fix. "
                   "A fix that makes things worse is undone automatically.")
        if sc:
            df = pd.DataFrame([{"round": s["iteration"], "score": s["overall"]} for s in sc["iterations"]]).set_index("round")
            st.line_chart(df, y_label="share correct", x_label="improvement round")
            st.caption(f"Why it stopped: {sc['stop_reason']}")
        iterations_view(run)
    with t3:
        ledger_view(run)
    with t4:
        st.markdown((run / "report.md").read_text(encoding="utf-8") if (run / "report.md").exists() else "_no report_")
    with t5:
        if sc:
            st.caption(f"AI usage for this build: {sc['budget']['tokens_total']:,} tokens")
        if (run / "requirements.md").exists():
            with st.expander("Plan (requirements)"):
                st.markdown((run / "requirements.md").read_text(encoding="utf-8"))
        with st.expander("Assistant definition (agent.yaml)"):
            st.code((run / "agent.yaml").read_text(encoding="utf-8"), language="yaml")


# ====================================================================== 🌌 My Multiverse (history)
def select_agent(label: str | None, chat_id: str | None = None, chat_run: str | None = None) -> None:
    """Button callback: runs before the next render, so the Chat and Results dropdowns pick it up immediately."""
    ss = st.session_state
    if label:
        ss.portal_agent = label
    if chat_id:
        ss.chat_id, ss.chat_run = chat_id, chat_run
    elif label:
        ss.chat_id = None
    st.toast("Selected. Open the **Chat** tab.")


def multiverse_tab(ws: Workspace) -> None:
    st.markdown("#### History")
    mine, chats, acts = ws.my_runs(), ws.chats(), ws.activity()

    st.markdown("##### My assistants")
    if not mine:
        st.caption("Nothing yet. Assistants you build appear here.")
    cols = st.columns(3)
    for i, run in enumerate(mine):
        s = run_summary(run)
        with cols[i % 3]:
            card(esc(s["name"]), f"built {datetime.fromtimestamp(run.stat().st_mtime).strftime('%d %b %Y %H:%M')}",
                 [(f"{s['passed']}/{s['n']} test questions correct" if s["score"] is not None else "not tested", "ok")])
            st.button("Chat with it", key=f"open_{run.name}", on_click=select_agent, args=(agent_label(run, True),))

    st.markdown("##### My chats")
    if not chats:
        st.caption("No conversations yet.")
    opts = agent_options(ws)
    for sid, ch in chats[:30]:
        n = len(ch.get("messages", [])) // 2
        first = next((m["content"] for m in ch.get("messages", []) if m["role"] == "user"), "(empty)")
        with st.expander(f"{datetime.fromtimestamp(ch.get('updated', ch['created'])).strftime('%d %b %H:%M')} · "
                         f"{ch['agent']} · {n} turn(s) · “{first[:60]}”"):
            for m in ch.get("messages", []):
                st.markdown(f"**{'you' if m['role'] == 'user' else 'agent'}:** {m['content']}")
            a, b = st.columns(2)
            label = next((k for k, v in opts.items() if str(v) == ch["run"]), None)
            a.button("Continue this chat", key=f"cont_{sid}", on_click=select_agent, args=(label, sid, ch["run"]))
            if b.button("Delete", key=f"del_{sid}"):
                ws.delete_chat(sid)
                ws.log("chat_deleted", chat=sid)
                st.rerun()

    with st.expander("Activity log"):
        if acts:
            st.dataframe(pd.DataFrame([{"time": datetime.fromtimestamp(a["t"]).strftime("%Y-%m-%d %H:%M:%S"),
                                        "event": a["event"], **{k: v for k, v in a.items() if k not in ("t", "event")}}
                                       for a in acts]), width="stretch", hide_index=True)


# ====================================================================== 🛡️ Admin
LEDGER_ICONS = {"Groundability guard": ":material/fact_check:", "Tool selection": ":material/handyman:",
                "Eval generation": ":material/quiz:", "Judge": ":material/gavel:",
                "Agent answers": ":material/report:", "Optimizer": ":material/tune:"}


def ledger_view(run: Path) -> None:
    st.caption("ForgeAI uses a small AI model, which can make mistakes, so every step double-checks the AI's work. "
               "Each item below is a mistake that was caught and blocked before it reached your assistant.")
    L = build_ledger(run)
    st.markdown(f'<div class="card" style="text-align:center;padding:20px">'
                f'<div style="font-size:2.6rem;font-weight:700;line-height:1">{L["total"]}</div>'
                f'<div class="muted">AI mistakes caught and blocked while building this assistant</div></div>',
                unsafe_allow_html=True)
    for stage in STAGES:
        items = [e for e in L["entries"] if e["stage"] == stage]
        if not items:
            continue
        with st.expander(f"{stage} · {len(items)}", icon=LEDGER_ICONS[stage]):
            for e in items:
                st.markdown(f'<div class="card"><h4>{esc(e["title"])}</h4><div class="muted">{esc(e["detail"])}</div>'
                            f'<span class="pill">check: {esc(e["check"])}</span></div>', unsafe_allow_html=True)


def iterations_view(run: Path) -> None:
    files = sorted((run / "iterations").glob("iter_*.json"), key=lambda p: int(p.stem.split("_")[1])) \
        if (run / "iterations").exists() else []
    if len(files) < 2:
        st.caption("No fixes were attempted for this assistant.")
        return
    st.markdown("**Look at one improvement round**")
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    qtext = {r["case_id"]: r["question"] for r in recs[0]["results"]}
    i = st.select_slider("Round", options=[r["iteration"] for r in recs[1:]], key=f"iter_{run.name}")
    rec = next(r for r in recs if r["iteration"] == i)
    prev = recs[0]["scorecard"]
    for r in recs[1:i]:
        if r["decision"] == "kept":
            prev = r["scorecard"]
    s, d = rec["scorecard"], rec.get("delta") or {}
    c1, c2, c3 = st.columns(3)
    c1.metric("Fix kept or undone?", rec["decision"].upper())
    c2.metric("Correct answers", f"{s['passed']}/{s['n']}", f"{s['passed'] - prev['passed']:+d} vs previous")
    c3.metric("Change on practice questions", f"{d.get('dev_gain', 0):+d}",
              help="Change in correct answers on the questions used for improving (hidden questions excluded).")
    a, b = st.columns(2)
    with a:
        st.markdown("**Fixed by this change**")
        for cid in d.get("fixed") or []:
            st.markdown(f"- `{cid}` {esc(qtext.get(cid, ''))[:110]}")
        if not d.get("fixed"):
            st.caption("none")
    with b:
        st.markdown("**Broken by this change**")
        for cid in d.get("broke") or []:
            st.markdown(f"- `{cid}` {esc(qtext.get(cid, ''))[:110]}")
        if not d.get("broke"):
            st.caption("none")
    if rec["changes"]:
        st.markdown("**Exactly what was changed** (red = removed, green = added)")
    for ch in rec["changes"]:
        st.markdown(f"**`{ch['target']}`** · {ch['category']} · *{ch['status']}*  \n{esc(ch['reason'])}")
        diff = "\n".join(difflib.unified_diff(ch["before"].splitlines(), ch["after"].splitlines(),
                                              "before", "after", lineterm=""))
        st.code(diff or f"{ch['before']}  →  {ch['after']}", language="diff")
    for ev in rec.get("optimizer_events", []):
        st.warning(f"A proposed change to `{ev['section']}` was blocked: {'; '.join(ev.get('problems', []))}")


def admin_tab() -> None:
    st.markdown("#### Admin: users")
    st.dataframe(pd.DataFrame([{**u, "created": datetime.fromtimestamp(u["created"]).strftime("%Y-%m-%d")}
                               for u in auth.list_users()]), width="stretch", hide_index=True)
    with st.form("add_user"):
        st.markdown("Add a user")
        u = st.text_input("Username")
        p = st.text_input("Temporary password", type="password")
        role = st.selectbox("Role", ["user", "admin"])
        if st.form_submit_button("Create"):
            try:
                auth.create_user(u, p, role)
                st.success(f"Created {u}")
            except auth.AuthError as e:
                st.error(str(e))


# --------------------------------------------------------------------------- guided tour
# A floating guide card (bottom-right) that walks a first-time user through the app while the page stays
# usable. The part of the screen each step talks about glows. Shown once per account (flag file in the
# workspace); reviewer sessions get a fresh workspace, so every reviewer sees it on entry.
TOUR = [
    (None, ":material/waving_hand:", "Welcome to ForgeAI",
     "ForgeAI builds a tested AI assistant from a short description and your documents. "
     "This 40-second tour shows you around. You can keep using the page while it runs."),
    (1, ":material/construction:", "Build",
     "Describe the assistant you want and upload its documents. ForgeAI asks up to 5 questions, flags topics "
     "your documents don't cover, lets you approve the plan, then builds and tests the assistant."),
    (2, ":material/chat:", "Chat",
     "Talk to any assistant, including the ready-made examples. Every answer shows the document passages it "
     "came from. Pick a reply language (English, Hindi, Hinglish, Tamil and more)."),
    (3, ":material/insights:", "Results",
     "See how each assistant scored on 20+ automatic tests, what the factory changed to improve it, and "
     "the safety checks: every time ForgeAI refused to trust its own output."),
    (4, ":material/history:", "History",
     "Your own assistants and past chats live here. Continue a conversation or delete it. Everything is private to you."),
    ("sidebar", ":material/account_circle:", "Your sidebar",
     "Your profile and remaining builds, the light/dark switch, and log out. You can restart this tour here any time."),
    (None, ":material/rocket_launch:", "You're all set",
     "Quickest way to see it in action: open **Chat**, talk to an example assistant, then check its **Results**."),
]

TOUR_CSS = """<style>
.st-key-tour { position:fixed; right:22px; bottom:22px; width:min(370px, calc(100vw - 32px)); z-index:999990;
  background:var(--surface); border:1px solid var(--accent-border); border-radius:14px; padding:16px 16px 10px;
  box-shadow:0 18px 50px var(--shadow), 0 0 0 1px var(--border); animation:tour-in .35s ease-out; }
@keyframes tour-in { from { opacity:0; transform:translateY(14px) scale(.98); } to { opacity:1; transform:none; } }
.tour-head { display:flex; align-items:center; justify-content:space-between; font-size:.72rem; letter-spacing:.12em;
  text-transform:uppercase; color:var(--muted); margin-bottom:6px; }
.tour-dots i { display:inline-block; width:6px; height:6px; border-radius:50%%; margin-left:4px; background:var(--border); }
.tour-dots i.on { background:var(--ink); }
@keyframes tour-glow { 0%%,100%% { box-shadow:0 0 0 0 var(--glow); } 50%% { box-shadow:0 0 0 6px var(--glow), 0 0 22px var(--glow); } }
%(target)s
</style>"""


def _tour_target_css(target) -> str:
    if target == "sidebar":
        return 'section[data-testid="stSidebar"] { animation:tour-glow 1.6s ease-in-out infinite; }'
    if isinstance(target, int):
        # the main tab bar only, not the tab bars nested inside a tab
        sel = (f'div[data-baseweb="tab-list"]:not([role="tabpanel"] *) '
               f'button[role="tab"]:nth-of-type({target})')
        return (f'{sel} {{ animation:tour-glow 1.6s ease-in-out infinite; border-radius:8px; '
                f'outline:1px solid var(--accent-border); }}')
    return ""


def _tour_flag(ws: Workspace) -> Path:
    return ws.root / ".tour_done"


def guided_tour(ws: Workspace) -> None:
    if "tour_step" not in st.session_state:
        st.session_state.tour_step = None if _tour_flag(ws).exists() else 0
    step = st.session_state.tour_step
    if step is None:
        return

    def finish() -> None:
        _tour_flag(ws).write_text(str(int(time.time())), encoding="utf-8")
        st.session_state.tour_step = None

    target, icon, title, body = TOUR[step]
    st.markdown(TOUR_CSS % {"target": _tour_target_css(target)}, unsafe_allow_html=True)
    with st.container(key="tour"):
        dots = "".join(f'<i class="{"on" if i == step else ""}"></i>' for i in range(len(TOUR)))
        html(f'<div class="tour-head"><span>Tour · {step + 1} of {len(TOUR)}</span>'
             f'<span class="tour-dots">{dots}</span></div>')
        st.markdown(f"**{title}**")
        hint = " Click the glowing tab to look inside." if isinstance(target, int) else ""
        st.markdown(f'<div style="color:var(--muted);font-size:.92rem;line-height:1.5">{body}{hint}</div>',
                    unsafe_allow_html=True)
        last = step == len(TOUR) - 1
        c1, c2, c3 = st.columns([1, 1, 1.25])
        if c1.button("Skip" if not last else "Close", key="tour_skip", type="tertiary"):
            finish()
            st.rerun()
        if step > 0 and c2.button("Back", key="tour_back"):
            st.session_state.tour_step = step - 1
            st.rerun()
        if c3.button("Finish" if last else "Next", key="tour_next", type="primary", icon=icon, width="stretch"):
            if last:
                finish()
            else:
                st.session_state.tour_step = step + 1
            st.rerun()


def safely(fn, *args) -> None:
    """Run one tab. A failing AI call shows a clear message instead of a traceback."""
    try:
        fn(*args)
    except LLMError as e:
        if "No API key" in str(e):
            st.error("The server's AI key is not configured, so building is unavailable right now. "
                     "The example assistants' results are still viewable in **Results**.",
                     icon=":material/key_off:")
        else:
            st.error(f"The AI service could not answer: {e}", icon=":material/cloud_off:")


def main() -> None:
    inject_theme(current_theme())
    user = require_login()
    if not user:
        return
    ws = Workspace(user["username"])
    settings = sidebar(user, ws)
    topbar(user)
    guided_tour(ws)
    with st.expander("New here? How to use ForgeAI", icon=":material/help:", expanded=not ws.my_runs()):
        how_it_works()
        st.caption("Quickest way to see it in action: open **Chat** and talk to one of the example assistants. "
                   "Then check its **Results**.")
    names = [":material/construction: Build", ":material/chat: Chat", ":material/insights: Results",
             ":material/history: History"] + ([":material/shield_person: Admin"] if user["role"] == "admin" else [])
    tabs = st.tabs(names)
    with tabs[0]:
        safely(forge_tab, user, ws, settings)
    with tabs[1]:
        safely(portal_tab, ws, settings)
    with tabs[2]:
        results_tab(ws)
    with tabs[3]:
        multiverse_tab(ws)
    if user["role"] == "admin":
        with tabs[4]:
            admin_tab()


main()
