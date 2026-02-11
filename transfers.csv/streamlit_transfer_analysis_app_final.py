# streamlit_transfer_analysis_app_final.py
# FINAL YEAR VERSION – PREMIUM PLAYER ANALYTICS DASHBOARD WITH LOGIN
# - Streamlit UI (VS Code friendly)
# - SQLite login system (admin + users)
# - CSV + optional Live API (API-Football)
# - Premium dark UI + player cards
# - Team Builder & Transfer Impact graphs
# - KMeans clusters
# - RandomForest / GradientBoosting value prediction
# - Similar players & radar
# - PDF & Excel report generator
#
# RUN from terminal (in this folder):
#   streamlit run streamlit_transfer_analysis_app_final.py

import os
import time
import datetime
from io import BytesIO
import sqlite3
import hashlib

import numpy as np
import pandas as pd
import requests
from PIL import Image

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

# Optional: PDF support
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import ImageReader, simpleSplit
    reportlab_available = True
except Exception:
    reportlab_available = False

# =========================================
# BASIC PAGE CONFIG + CUSTOM CSS
# =========================================
st.set_page_config(
    page_title="Impact of Player Transfer on Team Performance in European Football Leagues",
    layout="wide",
    page_icon="⚽",
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top, #1e3c72 0, #090909 45%, #02040a 100%);
        color: #f5f7fb;
        font-family: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, "Roboto", sans-serif;
    }
    .big-title {
        font-size: 30px !important;
        font-weight: 800;
        letter-spacing: 0.03em;
    }
    .sub-title {
        font-size: 15px !important;
        color: #c9d6ff;
    }
    .premium-card {
        background: linear-gradient(135deg, rgba(255,255,255,0.08), rgba(255,255,255,0.02));
        border-radius: 16px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 12px 24px rgba(0,0,0,0.45);
        border: 1px solid rgba(255,255,255,0.06);
        backdrop-filter: blur(10px);
    }
    .player-main-name {
        font-size: 22px;
        font-weight: 700;
    }
    .player-sub {
        font-size: 13px;
        color: #d3e0ff;
    }
    .metric-label {
        font-size: 11px;
        text-transform: uppercase;
        color: #a9b4d8;
    }
    .metric-value {
        font-size: 19px;
        font-weight: 800;
    }
    .section-label {
        font-size: 17px;
        font-weight: 600;
        margin-top: 10px;
        margin-bottom: 4px;
    }
    .footer {
        font-size: 13px;
        color: #9aa5c4;
        padding-top: 8px;
        text-align: right;
    }
    .fade-in {
        animation: fadeIn 0.7s ease-in-out;
    }
    @keyframes fadeIn {
        from {opacity:0; transform: translateY(6px);}
        to {opacity:1; transform: translateY(0);}
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================
# LOGIN SYSTEM (SQLite) – ADMIN: Vini / vini@123
# =========================================
DB_PATH = "users.db"


def init_db():
    """Create users table and default admin if missing."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password_hash TEXT,
            is_admin INTEGER DEFAULT 0
        )
        """
    )
    conn.commit()

    admin_username = "Vini"
    admin_password = "vini@123"
    admin_hash = hashlib.sha256(admin_password.encode()).hexdigest()

    c.execute("SELECT id FROM users WHERE username = ?", (admin_username,))
    if c.fetchone() is None:
        c.execute(
            "INSERT INTO users (username, password_hash, is_admin) VALUES (?, ?, 1)",
            (admin_username, admin_hash),
        )
        conn.commit()

    conn.close()


def verify_user(username: str, password: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "SELECT password_hash, is_admin FROM users WHERE username = ?",
        (username,),
    )
    row = c.fetchone()
    conn.close()
    if row is None:
        return False, False
    stored_hash, is_admin = row
    input_hash = hashlib.sha256(password.encode()).hexdigest()
    if input_hash == stored_hash:
        return True, bool(is_admin)
    return False, False


def create_user(username: str, password: str):
    if not username or not password:
        return False, "Username and password are required."
    if len(password) < 4:
        return False, "Password should be at least 4 characters."

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        pwd_hash = hashlib.sha256(password.encode()).hexdigest()
        c.execute(
            "INSERT INTO users (username, password_hash, is_admin) VALUES (?, ?, 0)",
            (username, pwd_hash),
        )
        conn.commit()
        conn.close()
        return True, "User created successfully. You can login now."
    except sqlite3.IntegrityError:
        conn.close()
        return False, "Username already exists. Choose a different one."
    except Exception as e:
        conn.close()
        return False, f"Error creating user: {e}"


# Init DB and session states
init_db()
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False
    st.session_state["username"] = None
    st.session_state["is_admin"] = False


def login_view():
    st.markdown(
        '<div class="big-title">⚽ Impact of Player Transfer on Team Performance</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sub-title">Premium analytics dashboard – please login to continue.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    tab_login, tab_signup = st.tabs(["Login", "Sign up"])

    with tab_login:
        st.subheader("Login")
        username = st.text_input("Username", key="login_user")
        password = st.text_input("Password", type="password", key="login_pass")
        if st.button("🔐 Login"):
            ok, is_admin = verify_user(username, password)
            if ok:
                st.session_state["logged_in"] = True
                st.session_state["username"] = username
                st.session_state["is_admin"] = is_admin
                st.success(f"Welcome, {username}! Redirecting...")
                st.rerun()
            else:
                st.error("Invalid username or password.")

    with tab_signup:
        st.subheader("Sign up (Normal User)")
        new_user = st.text_input("New username", key="signup_user")
        new_pass = st.text_input("New password", type="password", key="signup_pass")
        if st.button("✏️ Create account"):
            ok, msg = create_user(new_user, new_pass)
            if ok:
                st.success(msg)
            else:
                st.error(msg)


# If not logged in → show login page and stop
if not st.session_state["logged_in"]:
    login_view()
    st.stop()

# If logged in, show header + dashboard
st.markdown(
    '<div class="big-title">⚽ Impact of Player Transfer on Team Performance</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">Premium analytics dashboard – CSV + API, ML models, clusters, radar & reports.</div>',
    unsafe_allow_html=True,
)
st.markdown("---")

# Sidebar login info + logout
st.sidebar.markdown(f"**Logged in as:** `{st.session_state['username']}`")
if st.session_state["is_admin"]:
    st.sidebar.markdown("🛡️ **Role:** Admin")
else:
    st.sidebar.markdown("👤 **Role:** User")

if st.sidebar.button("Logout"):
    st.session_state["logged_in"] = False
    st.session_state["username"] = None
    st.session_state["is_admin"] = False
    st.rerun()

# =========================================
# HELPER FUNCTIONS
# =========================================
def safe_get(df, candidates):
    """Return first matching column from list of candidates (case-insensitive + contains)."""
    cols = list(df.columns)
    cols_lower = [c.lower() for c in cols]
    for cand in candidates:
        cand_lower = cand.lower()
        for i, c in enumerate(cols_lower):
            if cand_lower == c or cand_lower in c:
                return cols[i]
    return None


def normalize_positions(s):
    try:
        if pd.isna(s):
            return s
        if isinstance(s, str):
            for sep in [",", ";", "/", "\\", "|"]:
                if sep in s:
                    return s.split(sep)[0].strip()
            parts = s.split()
            if len(parts) > 1:
                return parts[0].strip()
            return s.strip()
    except Exception:
        return s
    return s


def create_radar_figure(row, attrs, player_name: str):
    """Create a radar chart of selected numeric attributes for a player."""
    vals = [
        float(row[a]) if (a in row.index and not pd.isna(row[a])) else 0.0
        for a in attrs
    ]
    arr = np.array(vals, dtype=float)
    if arr.max() > 0:
        scaled = (arr / (arr.max() if arr.max() > 0 else 1)) * 100
    else:
        scaled = arr

    theta = [a.replace("_", " ").title() for a in attrs] + [
        attrs[0].replace("_", " ").title()
    ]
    r = list(scaled) + [scaled[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=r,
            theta=theta,
            fill="toself",
            name=player_name,
        )
    )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=False,
        title=f"{player_name} — Attribute Radar",
    )
    return fig


def show_player_cards(
    row,
    name_col,
    pos_col,
    value_col,
    rating_col,
    potential_col,
    nat_col,
    age_col,
    demo_attrs,
    image=None,
):
    """Display a premium player card layout."""
    c1, c2, c3 = st.columns([1.1, 2, 1.3])

    with c1:
        st.markdown('<div class="premium-card fade-in">', unsafe_allow_html=True)
        if image is not None:
            st.image(
                image,
                use_column_width=True,
                caption=row.get(name_col, ""),
                output_format="PNG",
            )
        else:
            if "image_url" in row.index and pd.notna(row.get("image_url")):
                try:
                    st.image(row["image_url"], use_column_width=True)
                except Exception:
                    st.write("No image available.")
            else:
                st.write("No player photo. (Add image_url in CSV or upload one.)")
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="premium-card fade-in">', unsafe_allow_html=True)
        st.markdown(
            f'<div class="player-main-name">{row.get(name_col, "Player")}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="player-sub">Position: {row.get(pos_col,"N/A")} &nbsp;&nbsp; | &nbsp;&nbsp; Nationality: {row.get(nat_col,"N/A")}</div>',
            unsafe_allow_html=True,
        )
        st.markdown("---")
        m1, m2, m3, m4 = st.columns(4)

        # Age
        with m1:
            st.markdown('<div class="metric-label">Age</div>', unsafe_allow_html=True)
            try:
                age_val = (
                    int(row.get(age_col))
                    if age_col and not pd.isna(row.get(age_col))
                    else "N/A"
                )
            except Exception:
                age_val = row.get(age_col, "N/A")
            st.markdown(
                f'<div class="metric-value">{age_val}</div>',
                unsafe_allow_html=True,
            )

        # Overall
        with m2:
            st.markdown('<div class="metric-label">Overall</div>', unsafe_allow_html=True)
            try:
                ov = (
                    int(row.get(rating_col))
                    if rating_col and not pd.isna(row.get(rating_col))
                    else "N/A"
                )
            except Exception:
                ov = row.get(rating_col, "N/A")
            st.markdown(
                f'<div class="metric-value">{ov}</div>',
                unsafe_allow_html=True,
            )

        # Potential
        with m3:
            st.markdown(
                '<div class="metric-label">Potential</div>', unsafe_allow_html=True
            )
            try:
                pot = (
                    int(row.get(potential_col))
                    if potential_col and not pd.isna(row.get(potential_col))
                    else "N/A"
                )
            except Exception:
                pot = row.get(potential_col, "N/A")
            st.markdown(
                f'<div class="metric-value">{pot}</div>',
                unsafe_allow_html=True,
            )

        # Market value
        with m4:
            st.markdown(
                '<div class="metric-label">Market Value</div>', unsafe_allow_html=True
            )
            if value_col and value_col in row.index and not pd.isna(row.get(value_col)):
                try:
                    v = f"€{int(float(row.get(value_col))):,}"
                except Exception:
                    v = str(row.get(value_col))
            else:
                v = "N/A"
            st.markdown(
                f'<div class="metric-value">{v}</div>',
                unsafe_allow_html=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)

    with c3:
        st.markdown('<div class="premium-card fade-in">', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-label">Key Attributes</div>',
            unsafe_allow_html=True,
        )
        if not demo_attrs:
            st.write("No suitable attribute columns (pace, dribbling, etc.).")
        else:
            for a in demo_attrs:
                if a in row.index:
                    try:
                        val = int(row.get(a))
                    except Exception:
                        val = row.get(a)
                    st.write(f"• {a.replace('_', ' ').title()}: **{val}**")
        st.markdown("</div>", unsafe_allow_html=True)


def fetch_players_from_api(apikey, leagues, season):
    """Fetch players from API-Football and map to dataframe."""
    headers = {"x-apisports-key": apikey}
    base = "https://v3.football.api-sports.io"
    all_players = []

    for league_id in leagues:
        page = 1
        while True:
            try:
                url = f"{base}/players"
                params = {"league": int(league_id), "season": int(season), "page": page}
                resp = requests.get(url, headers=headers, params=params, timeout=15)
                if resp.status_code != 200:
                    st.sidebar.write(
                        f"API returned status {resp.status_code} for league {league_id}: {resp.text[:200]}"
                    )
                    break
                j = resp.json()
                items = j.get("response", [])
                if not items:
                    break

                for it in items:
                    pl = it.get("player", {})
                    stats_list = it.get("statistics", [])
                    stats0 = stats_list[0] if stats_list else {}
                    team = stats0.get("team", {})
                    games = stats0.get("games", {})
                    goals = stats0.get("goals", {})
                    shots = stats0.get("shots", {})
                    passes = stats0.get("passes", {})
                    tackles = stats0.get("tackles", {})
                    cards = stats0.get("cards", {})

                    player_row = {
                        "name": pl.get("name"),
                        "full_name": pl.get("name"),
                        "age": pl.get("age"),
                        "nationality": pl.get("nationality"),
                        "team": team.get("name"),
                        "team_id": team.get("id"),
                        "position": games.get("position") or pl.get("position"),
                        "appearances": games.get("appearances"),
                        "minutes": games.get("minutes"),
                        "rating": games.get("rating"),
                        "goals_total": goals.get("total"),
                        "assists": goals.get("assists"),
                        "shots_on": shots.get("on"),
                        "passes_total": passes.get("total"),
                        "tackles_total": tackles.get("total"),
                        "red_cards": cards.get("red"),
                        "yellow_cards": cards.get("yellow"),
                        "image_url": pl.get("photo"),
                        "value_euro": None,
                        "overall_rating": games.get("rating"),
                        "potential": None,
                        "league": league_id,
                    }
                    all_players.append(player_row)

                page += 1
                time.sleep(0.2)
            except Exception as e:
                st.sidebar.write(f"API fetch error for league {league_id}: {e}")
                break

    if not all_players:
        return pd.DataFrame()

    df_api = pd.DataFrame(all_players)
    df_api.columns = [c.strip().lower().replace(" ", "_") for c in df_api.columns]
    return df_api


# =========================================
# DATA SOURCE SELECTION – CSV + OPTIONAL API
# =========================================
st.sidebar.header("1️⃣ Data Source")

data_source = st.sidebar.radio(
    "Choose data source",
    ["Upload CSV (recommended)", "Live API (API-Football)"],
    index=0,
)

api_key = None
api_use = False
default_leagues = [39]
season = 2023

if data_source.startswith("Live API"):
    st.sidebar.markdown("**API-Football settings**")
    api_key = st.sidebar.text_input(
        "Paste API key (x-apisports-key)", value="YOUR_API_KEY_HERE"
    )
    api_use = st.sidebar.checkbox("Use Live API now", value=False)
    st.sidebar.markdown(
        "Common league IDs: 39=Premier League, 140=LaLiga, 135=Serie A, 78=Bundesliga, 61=Ligue 1"
    )
    default_leagues = st.sidebar.multiselect(
        "Select leagues (IDs)",
        options=[39, 140, 135, 78, 61],
        default=[39],
    )
    season = st.sidebar.number_input(
        "Season (year)", min_value=2000, max_value=2100, value=2023, step=1
    )

uploaded_csv = None
if data_source.startswith("Upload") or not api_use:
    uploaded_csv = st.sidebar.file_uploader(
        "Upload your FIFA-style CSV file", type=["csv"], key="csv_uploader"
    )
    if data_source.startswith("Upload") and uploaded_csv is None:
        st.info("Upload your CSV (with columns like name, age, overall, value_eur, etc.).")

# =========================================
# LOAD DATA
# =========================================
df = pd.DataFrame()

if data_source.startswith("Live API") and api_use:
    if not api_key or api_key == "YOUR_API_KEY_HERE":
        st.sidebar.warning("Provide a valid API-Football key or switch to CSV upload.")
        if uploaded_csv is not None:
            df = pd.read_csv(uploaded_csv)
        else:
            st.stop()
    else:
        with st.spinner("Fetching from API-Football..."):
            df_api = fetch_players_from_api(api_key, default_leagues, season)
        if df_api.empty:
            st.sidebar.error("API returned no data. Falling back to CSV if available.")
            if uploaded_csv is not None:
                df = pd.read_csv(uploaded_csv)
            else:
                st.stop()
        else:
            df = df_api.copy()
else:
    if uploaded_csv is None:
        st.info("Please upload your CSV (or switch to Live API).")
        st.stop()
    df = pd.read_csv(uploaded_csv)

# Normalise column names
df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

# =========================================
# COLUMN DETECTION
# =========================================
name_col = safe_get(df, ["name", "full_name", "player"])
pos_col = safe_get(df, ["positions", "position", "preferred_position"])
age_col = safe_get(df, ["age", "birth_date"])
nat_col = safe_get(df, ["nationality", "country"])
team_col = safe_get(df, ["national_team", "club", "club_name", "team"])
value_col = safe_get(df, ["value_euro", "value_eur", "market_value", "value"])
rating_col = safe_get(df, ["overall_rating", "overall", "rating"])
potential_col = safe_get(df, ["potential"])

demo_attrs = [
    c
    for c in [
        "pace",
        "dribbling",
        "finishing",
        "short_passing",
        "ball_control",
        "stamina",
        "strength",
        "vision",
        "acceleration",
        "sprint_speed",
    ]
    if c in df.columns
]

# Normalise positions
if pos_col and pos_col in df.columns:
    df[pos_col] = df[pos_col].apply(
        lambda x: normalize_positions(x) if pd.notna(x) else x
    )

# =========================================
# LEAGUE / GROUPING PROXY
# =========================================
st.sidebar.header("2️⃣ League / Grouping Proxy")

detected_league_col = safe_get(df, ["league", "competition", "domestic_league"])
proxy_options = []

if detected_league_col:
    proxy_options.append(f"Use existing ({detected_league_col})")
if nat_col:
    proxy_options.append("nationality (use as League proxy)")
if pos_col:
    proxy_options.append("positions (use as League proxy)")
if value_col:
    proxy_options.append("value_tier (High / Medium / Low)")

if not proxy_options:
    proxy_options = ["no proxy available"]

selected_proxy = st.sidebar.selectbox("Choose League proxy", proxy_options, index=0)

league_derived_col = "league_derived"
df[league_derived_col] = np.nan
league_col = None

if selected_proxy.startswith("Use existing"):
    used_col = detected_league_col
    if used_col in df.columns:
        df[league_derived_col] = df[used_col]
    league_col = used_col
elif selected_proxy.startswith("nationality") and nat_col in df.columns:
    df[league_derived_col] = df[nat_col]
    league_col = league_derived_col
elif selected_proxy.startswith("positions") and pos_col in df.columns:
    df[league_derived_col] = df[pos_col]
    league_col = league_derived_col
elif selected_proxy.startswith("value_tier") and value_col in df.columns:
    try:
        vals = pd.to_numeric(df[value_col], errors="coerce")
        q_low = vals.quantile(0.33)
        q_high = vals.quantile(0.66)

        def tier(v):
            try:
                v = float(v)
                if v >= q_high:
                    return "High"
                if v >= q_low:
                    return "Medium"
                return "Low"
            except Exception:
                return "Unknown"

        df[league_derived_col] = vals.apply(tier)
        league_col = league_derived_col
    except Exception:
        df[league_derived_col] = "Unknown"
        league_col = league_derived_col
else:
    if team_col and team_col in df.columns:
        df[league_derived_col] = df[team_col]
        league_col = league_derived_col
    else:
        league_col = None

# =========================================
# SIDEBAR FILTERS
# =========================================
st.sidebar.header("3️⃣ Filters")

if st.sidebar.button("🔄 Reset Filters"):
    for k in list(st.session_state.keys()):
        if k not in ["logged_in", "username", "is_admin"]:
            try:
                del st.session_state[k]
            except Exception:
                pass
    st.experimental_rerun()

# League filter
if league_col and league_col in df.columns:
    leagues = ["All"] + sorted(df[league_col].dropna().astype(str).unique().tolist())
else:
    leagues = ["All"]
selected_league = st.sidebar.selectbox("League / Group", leagues)

# Nationality filter
if nat_col and nat_col in df.columns:
    nat_options = ["All"] + sorted(df[nat_col].dropna().unique().tolist())
else:
    nat_options = ["All"]
selected_nationality = st.sidebar.multiselect(
    "Nationality (multi)", nat_options if nat_options else ["All"], default=["All"]
)

# Position filter
if pos_col and pos_col in df.columns:
    pos_options = ["All"] + sorted(df[pos_col].dropna().unique().tolist())
else:
    pos_options = ["All"]
selected_positions = st.sidebar.multiselect(
    "Position (multi)", pos_options if pos_options else ["All"], default=["All"]
)

# Name search
search_name = st.sidebar.text_input("Search player name (partial allowed)")

# Age range
if age_col and age_col in df.columns:
    try:
        df[age_col] = pd.to_numeric(df[age_col], errors="coerce")
        amin = int(df[age_col].dropna().min()) if df[age_col].dropna().shape[0] > 0 else 16
        amax = int(df[age_col].dropna().max()) if df[age_col].dropna().shape[0] > 0 else 45
    except Exception:
        amin, amax = 16, 45
    age_range = st.sidebar.slider("Age range", amin, amax, (amin, amax))
else:
    age_range = None

# Rating range
if rating_col and rating_col in df.columns:
    r_series = pd.to_numeric(df[rating_col], errors="coerce")
    if r_series.dropna().shape[0] > 0:
        rmin = int(r_series.min())
        rmax = int(r_series.max())
    else:
        rmin, rmax = 30, 99
    rating_range = st.sidebar.slider("Overall rating range", rmin, rmax, (rmin, rmax))
else:
    rating_range = None

with st.expander("ℹ Detected columns (auto-mapped)"):
    st.write(
        {
            "name_col": name_col,
            "positions_col": pos_col,
            "league_source": league_col,
            "nationality_col": nat_col,
            "age_col": age_col,
            "value_col": value_col,
            "rating_col": rating_col,
            "potential_col": potential_col,
            "team_col": team_col,
        }
    )
    st.write(
        "If grouping doesn't look like a league, change 'League proxy' in sidebar."
    )

# =========================================
# APPLY FILTERS
# =========================================
df_view = df.copy()

if selected_league != "All" and league_col and league_col in df_view.columns:
    df_view = df_view[df_view[league_col].astype(str) == selected_league]

if selected_nationality and selected_nationality != ["All"] and nat_col in df_view.columns:
    chosen = [x for x in selected_nationality if x != "All"]
    if chosen:
        df_view = df_view[df_view[nat_col].isin(chosen)]

if selected_positions and selected_positions != ["All"] and pos_col in df_view.columns:
    chosenp = [x for x in selected_positions if x != "All"]
    if chosenp:
        df_view = df_view[df_view[pos_col].isin(chosenp)]

if age_range and age_col and age_col in df_view.columns:
    df_view = df_view[
        df_view[age_col].between(age_range[0], age_range[1], inclusive="both")
    ]

if rating_range and rating_col and rating_col in df_view.columns:
    r_temp = pd.to_numeric(df_view[rating_col], errors="coerce")
    df_view = df_view[
        r_temp.between(rating_range[0], rating_range[1], inclusive="both")
    ]

if search_name and name_col and name_col in df_view.columns:
    df_view = df_view[df_view[name_col].str.contains(search_name, case=False, na=False)]

st.markdown(f"### 🎯 After filters: **{len(df_view):,}** players")

# =========================================
# TABS LAYOUT
# =========================================
tab_overview, tab_visuals, tab_team, tab_ml, tab_similar, tab_reports = st.tabs(
    ["Overview", "Visualizations", "Team Impact", "ML & Clusters", "Similar Players", "Reports"]
)

# =========================================
# TAB 1 – OVERVIEW
# =========================================
with tab_overview:
    k1, k2, k3, k4 = st.columns(4)

    k1.metric("Players", f"{len(df_view):,}")
    if age_col and age_col in df_view.columns:
        k2.metric("Avg Age", f"{df_view[age_col].dropna().mean():.1f}")
    else:
        k2.metric("Avg Age", "N/A")

    if rating_col and rating_col in df_view.columns:
        k3.metric(
            "Avg Rating",
            f"{pd.to_numeric(df_view[rating_col], errors='coerce').dropna().mean():.1f}",
        )
    else:
        k3.metric("Avg Rating", "N/A")

    if value_col and value_col in df_view.columns:
        vals = pd.to_numeric(df_view[value_col], errors="coerce")
        if vals.dropna().shape[0] > 0:
            k4.metric("Total Value (€)", f"€{int(vals.sum()):,}")
        else:
            k4.metric("Total Value (€)", "N/A")
    else:
        k4.metric("Total Value (€)", "N/A")

    st.markdown("#### Filtered player table")
    sample_cols = [
        c
        for c in [
            name_col,
            pos_col,
            age_col,
            rating_col,
            potential_col,
            value_col,
            nat_col,
            league_col,
        ]
        if c and c in df_view.columns
    ]
    if sample_cols:
        st.dataframe(df_view[sample_cols].reset_index(drop=True), use_container_width=True)
    else:
        st.dataframe(df_view.head(100), use_container_width=True)

    csv_export = df_view.to_csv(index=False).encode("utf-8")
    st.download_button(
        "📥 Download filtered CSV",
        data=csv_export,
        file_name="filtered_players.csv",
        mime="text/csv",
    )

# =========================================
# TAB 2 – VISUALIZATIONS
# =========================================
with tab_visuals:
    st.markdown("### 📊 Visual Analytics – Value & Performance")

    # Top 10 by value
    if value_col and value_col in df_view.columns and name_col:
        try:
            df_view[value_col] = pd.to_numeric(df_view[value_col], errors="coerce")
            top10 = df_view.dropna(subset=[value_col]).nlargest(10, value_col)
            if len(top10) > 0:
                fig_top = px.bar(
                    top10,
                    x=name_col,
                    y=value_col,
                    color=league_col if league_col in df_view.columns else None,
                    title="Top 10 Players by Market Value",
                    labels={value_col: "Value (€)"},
                )
                st.plotly_chart(fig_top, use_container_width=True)
        except Exception:
            st.info("Unable to compute Top 10 by value.")

    col_a, col_b = st.columns(2)
    with col_a:
        if rating_col and rating_col in df_view.columns:
            fig_r = px.histogram(
                df_view,
                x=rating_col,
                nbins=20,
                title="Distribution of Overall Rating",
            )
            st.plotly_chart(fig_r, use_container_width=True)

    with col_b:
        if value_col and value_col in df_view.columns:
            fig_v = px.histogram(
                df_view,
                x=value_col,
                nbins=20,
                title="Distribution of Market Value (€)",
            )
            st.plotly_chart(fig_v, use_container_width=True)

    st.markdown("#### Rating vs Value (by Position)")
    if (
        value_col
        and rating_col
        and value_col in df_view.columns
        and rating_col in df_view.columns
        and pos_col in df_view.columns
    ):
        df_temp = df_view.copy()
        df_temp[value_col] = pd.to_numeric(df_temp[value_col], errors="coerce")
        df_temp[rating_col] = pd.to_numeric(df_temp[rating_col], errors="coerce")
        df_temp = df_temp.dropna(subset=[value_col, rating_col])
        if len(df_temp) > 0:
            fig_scatter = px.scatter(
                df_temp,
                x=rating_col,
                y=value_col,
                color=pos_col,
                hover_data=[name_col] if name_col else None,
                title="Rating vs Market Value by Position",
                labels={rating_col: "Overall Rating", value_col: "Value (€)"},
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            st.info("Not enough numeric rows to show scatter plot.")

# =========================================
# TAB 3 – TEAM BUILDER & TRANSFER IMPACT
# =========================================
with tab_team:
    st.markdown("### 🏟️ Team Builder & Transfer Impact")

    # Decide what to treat as "team"
    group_col = None
    label_name = "Team"
    if team_col and team_col in df_view.columns:
        group_col = team_col
        label_name = "Team"
    elif league_col and league_col in df_view.columns:
        group_col = league_col
        label_name = "League / Group"
    elif nat_col and nat_col in df_view.columns:
        group_col = nat_col
        label_name = "Nationality (proxy team)"
    else:
        st.info(
            "No team / league / nationality column found to group players. "
            "Team impact simulation is disabled."
        )
        group_col = None

    if group_col and group_col in df_view.columns and name_col and rating_col:
        groups = (
            df_view[group_col].dropna().astype(str).unique().tolist()
            if df_view.shape[0] > 0
            else []
        )
        if groups:
            selected_group = st.selectbox(
                f"Choose {label_name} for analysis", sorted(groups)
            )

            base_df = df_view[df_view[group_col].astype(str) == selected_group].copy()
            st.markdown(
                f"**Current {label_name}:** `{selected_group}` – "
                f"{len(base_df)} players in filtered view."
            )

            if not base_df.empty:
                # Build baseline metrics
                base_rating = (
                    pd.to_numeric(base_df[rating_col], errors="coerce")
                    .dropna()
                    .mean()
                    if rating_col in base_df.columns
                    else np.nan
                )
                if value_col and value_col in base_df.columns:
                    base_value = (
                        pd.to_numeric(base_df[value_col], errors="coerce")
                        .dropna()
                        .sum()
                    )
                else:
                    base_value = np.nan

                st.write(
                    f"- Baseline average rating: **{base_rating:.2f}**"
                    if not np.isnan(base_rating)
                    else "- Baseline rating not available"
                )
                st.write(
                    f"- Baseline total squad value: **€{int(base_value):,}**"
                    if not np.isnan(base_value)
                    else "- Baseline value not available"
                )

                st.markdown("---")
                st.markdown("#### Simulate transfer: add a player into this team")

                # Transfer player from entire dataset (not only this group)
                all_players_for_transfer = (
                    df[name_col].dropna().unique().tolist()
                    if name_col and name_col in df.columns
                    else []
                )
                transfer_name = st.selectbox(
                    "Select a player to transfer into this team",
                    all_players_for_transfer,
                )
                if transfer_name:
                    transfer_row = (
                        df[df[name_col] == transfer_name].iloc[0]
                        if not df[df[name_col] == transfer_name].empty
                        else None
                    )
                else:
                    transfer_row = None

                if transfer_row is not None:
                    st.write(f"📥 **Transfer in:** {transfer_row.get(name_col)}")

                    # Compute new metrics (after transfer)
                    after_count = len(base_df) + 1
                    # rating
                    if rating_col and rating_col in base_df.columns:
                        try:
                            base_ratings = pd.to_numeric(
                                base_df[rating_col], errors="coerce"
                            ).dropna()
                            transfer_rating = float(
                                transfer_row.get(rating_col)
                            ) if rating_col in transfer_row.index and not pd.isna(
                                transfer_row.get(rating_col)
                            ) else np.nan
                        except Exception:
                            base_ratings = pd.Series([], dtype=float)
                            transfer_rating = np.nan

                        if (
                            len(base_ratings) > 0
                            and not np.isnan(base_ratings.mean())
                            and not np.isnan(transfer_rating)
                        ):
                            after_rating = (base_ratings.sum() + transfer_rating) / (
                                len(base_ratings) + 1
                            )
                        else:
                            after_rating = np.nan
                    else:
                        after_rating = np.nan

                    # value
                    if value_col and value_col in base_df.columns:
                        try:
                            base_values = pd.to_numeric(
                                base_df[value_col], errors="coerce"
                            ).dropna()
                            transfer_value = float(
                                transfer_row.get(value_col)
                            ) if value_col in transfer_row.index and not pd.isna(
                                transfer_row.get(value_col)
                            ) else np.nan
                        except Exception:
                            base_values = pd.Series([], dtype=float)
                            transfer_value = np.nan

                        if (
                            len(base_values) > 0
                            and not np.isnan(base_values.sum())
                            and not np.isnan(transfer_value)
                        ):
                            after_value = base_values.sum() + transfer_value
                        else:
                            after_value = np.nan
                    else:
                        after_value = np.nan

                    # Plot impact bar charts
                    col_t1, col_t2 = st.columns(2)
                    if not np.isnan(base_rating) and not np.isnan(after_rating):
                        with col_t1:
                            df_rating_impact = pd.DataFrame(
                                {
                                    "Scenario": ["Before transfer", "After transfer"],
                                    "Average Rating": [base_rating, after_rating],
                                }
                            )
                            fig_tr = px.bar(
                                df_rating_impact,
                                x="Scenario",
                                y="Average Rating",
                                title="Impact on Team Average Rating",
                                text="Average Rating",
                            )
                            st.plotly_chart(fig_tr, use_container_width=True)
                    if not np.isnan(base_value) and not np.isnan(after_value):
                        with col_t2:
                            df_value_impact = pd.DataFrame(
                                {
                                    "Scenario": ["Before transfer", "After transfer"],
                                    "Total Value (€)": [base_value, after_value],
                                }
                            )
                            fig_tv = px.bar(
                                df_value_impact,
                                x="Scenario",
                                y="Total Value (€)",
                                title="Impact on Team Total Market Value",
                                text="Total Value (€)",
                            )
                            st.plotly_chart(fig_tv, use_container_width=True)

                    st.caption(
                        "Interpretation: if 'After transfer' bars are higher, this player "
                        "theoretically increases the overall quality/value of the squad."
                    )
            else:
                st.info("No players found in this group after filters.")
        else:
            st.info("No groups detected in current filtered view.")
    else:
        st.info("Team-based impact requires name, rating and some grouping column.")

# =========================================
# TAB 4 – ML & CLUSTERS
# =========================================
model_trained = False
feature_importances_df = None
cluster_run = False
cluster_counts = None

with tab_ml:
    st.markdown("### 🤖 Market Value Prediction (RandomForest & GradientBoost)")

    if value_col and value_col in df_view.columns:
        candidate_features = [rating_col, potential_col, age_col] + [
            c for c in demo_attrs if c in df_view.columns
        ]
        features = [c for c in candidate_features if c and c in df_view.columns]

        if len(features) >= 2:
            df_ml = df_view.dropna(subset=[value_col]).copy()
            df_ml[value_col] = pd.to_numeric(df_ml[value_col], errors="coerce")
            df_ml = df_ml.dropna(subset=[value_col])

            if df_ml.shape[0] >= 20:
                X = df_ml[features].fillna(0).astype(float)
                y = df_ml[value_col].astype(float)

                with st.spinner("Training RandomForest & GradientBoosting models..."):
                    rf = RandomForestRegressor(n_estimators=200, random_state=42)
                    gb = GradientBoostingRegressor(n_estimators=200, random_state=42)
                    rf.fit(X, y)
                    gb.fit(X, y)

                y_rf = rf.predict(X)
                y_gb = gb.predict(X)

                r2_rf = r2_score(y, y_rf)
                r2_gb = r2_score(y, y_gb)
                mae_rf = mean_absolute_error(y, y_rf)
                mae_gb = mean_absolute_error(y, y_gb)

                st.write(f"**RandomForest** – R²: `{r2_rf:.3f}` | MAE: `€{int(mae_rf):,}`")
                st.write(
                    f"**GradientBoosting** – R²: `{r2_gb:.3f}` | MAE: `€{int(mae_gb):,}`"
                )

                best_model = rf if r2_rf >= r2_gb else gb
                best_name = "RandomForest" if best_model is rf else "GradientBoosting"
                st.info(f"Using **{best_name}** as main prediction model (higher R²).")

                importances = best_model.feature_importances_
                feature_importances_df = (
                    pd.DataFrame({"feature": features, "importance": importances})
                    .sort_values("importance", ascending=False)
                )

                fig_fi = px.bar(
                    feature_importances_df,
                    x="importance",
                    y="feature",
                    orientation="h",
                    title="Feature Importances (best model)",
                    height=350,
                )
                st.plotly_chart(fig_fi, use_container_width=True)

                # Predicted vs Actual (sample)
                sample_n = min(200, df_ml.shape[0])
                sample_df = df_ml.sample(sample_n, random_state=1)
                sample_X = sample_df[features].fillna(0).astype(float)
                sample_df = sample_df.assign(predicted=best_model.predict(sample_X))

                fig_pred = px.scatter(
                    sample_df,
                    x=value_col,
                    y="predicted",
                    hover_data=[name_col] if name_col in df_ml.columns else None,
                    labels={value_col: "Actual (€)", "predicted": "Predicted (€)"},
                    title="Predicted vs Actual Market Values (sample)",
                )
                st.plotly_chart(fig_pred, use_container_width=True)

                st.session_state["ml_model"] = best_model
                st.session_state["ml_features"] = features
                model_trained = True
            else:
                st.info("Need at least 20 rows with valid market value to train models.")
        else:
            st.info(
                "Need at least 2 numeric feature columns for ML (rating, potential, age, attributes)."
            )
    else:
        st.info("No value column detected – ML prediction disabled.")

    st.markdown("---")
    st.markdown("### 🧬 Player Clusters (KMeans) – Discover Player Types")

    cluster_features = [rating_col, potential_col] + [
        c for c in demo_attrs if c in df_view.columns
    ]
    cluster_features = [c for c in cluster_features if c and c in df_view.columns]

    if len(cluster_features) >= 2 and df_view.shape[0] >= 10:
        k = st.slider("Number of clusters (k)", 2, 8, 3)
        Xc = df_view[cluster_features].fillna(0).astype(float)

        with st.spinner("Running KMeans clustering..."):
            km = KMeans(n_clusters=k, random_state=42)
            labels = km.fit_predict(Xc)

        df_view["_cluster"] = labels
        cluster_run = True
        cluster_counts = pd.Series(labels).value_counts().sort_index()

        st.write("Cluster counts:")
        st.write(cluster_counts)

        f1, f2 = cluster_features[0], cluster_features[1]
        fig_k = px.scatter(
            df_view,
            x=f1,
            y=f2,
            color="_cluster",
            hover_data=[name_col] if name_col else None,
            title=f"Clusters by {f1} & {f2}",
        )
        st.plotly_chart(fig_k, use_container_width=True)

        st.caption(
            "Interpretation: clusters with higher rating + potential → elite players; "
            "others → rotation / youth profiles."
        )
    else:
        st.info("Need at least 10 players and 2 numeric attributes for clustering.")

# =========================================
# TAB 5 – SIMILAR PLAYERS / COMPARISON
# =========================================
top_similar_cache = {}

with tab_similar:
    st.markdown("### 🧭 Similar Player Recommender")

    sim_features = [rating_col, potential_col] + [
        c for c in demo_attrs if c in df_view.columns
    ]
    sim_features = [c for c in sim_features if c and c in df_view.columns]

    if name_col and name_col in df_view.columns and len(sim_features) >= 2 and df_view.shape[0] >= 5:
        sel_player = st.selectbox(
            "Select a player to find similar profiles",
            df_view[name_col].dropna().unique(),
        )
        if sel_player:
            mat = df_view[sim_features].fillna(0).astype(float).values
            sim = cosine_similarity(mat)
            idx_map = {name: idx for idx, name in enumerate(df_view[name_col].tolist())}
            sel_idx = idx_map.get(sel_player, None)
            if sel_idx is not None:
                scores = list(enumerate(sim[sel_idx]))
                scores_sorted = sorted(scores, key=lambda x: x[1], reverse=True)
                top_sim_names = [df_view.iloc[i][name_col] for i, _ in scores_sorted[1:6]]
                st.write(f"Top similar players to **{sel_player}**:")
                st.write(top_sim_names)
                top_similar_cache[sel_player] = top_sim_names
            else:
                st.info("Selected player not in current filtered view.")
    else:
        st.info("Need name + at least 2 numeric attributes to compute similarity.")

    st.markdown("---")
    st.markdown("### 🆚 Player Summary & Comparison")

    uploaded_img = st.file_uploader(
        "Optional: upload a player image (PNG/JPG) for Player 1 card.",
        type=["png", "jpg", "jpeg"],
    )

    players_for_compare = (
        df_view[name_col].dropna().unique().tolist()
        if name_col and name_col in df_view.columns
        else []
    )

    p1_row = p2_row = None
    pil_image = None

    if players_for_compare:
        col1, col2 = st.columns(2)
        with col1:
            player1 = st.selectbox("Player 1", players_for_compare, index=0)
        with col2:
            player2 = st.selectbox(
                "Player 2 (optional)", ["None"] + players_for_compare, index=0
            )

        p1_row = (
            df_view[df_view[name_col] == player1].iloc[0] if player1 else None
        )
        p2_row = (
            df_view[df_view[name_col] == player2].iloc[0]
            if (player2 and player2 != "None")
            else None
        )

        if uploaded_img is not None:
            try:
                pil_image = Image.open(uploaded_img)
            except Exception:
                pil_image = None

        if p1_row is not None:
            show_player_cards(
                p1_row,
                name_col,
                pos_col,
                value_col,
                rating_col,
                potential_col,
                nat_col,
                age_col,
                demo_attrs,
                image=pil_image,
            )

            if demo_attrs:
                fig_radar = create_radar_figure(
                    p1_row, demo_attrs, p1_row.get(name_col)
                )
                st.plotly_chart(fig_radar, use_container_width=True)
            else:
                st.info("Not enough attribute columns to show radar chart.")

            # ML prediction for player 1 (if model trained)
            if "ml_model" in st.session_state and "ml_features" in st.session_state:
                model = st.session_state["ml_model"]
                feat = st.session_state["ml_features"]
                x_values = [
                    float(p1_row.get(f, 0))
                    if f in p1_row.index and not pd.isna(p1_row.get(f))
                    else 0.0
                    for f in feat
                ]
                pred_val = model.predict(np.array(x_values).reshape(1, -1))[0]
                if value_col and value_col in p1_row.index and not pd.isna(
                    p1_row.get(value_col)
                ):
                    try:
                        actual_val = float(p1_row.get(value_col))
                        diff = pred_val - actual_val
                        sign = "+" if diff >= 0 else "-"
                        st.success(
                            f"Predicted Value: €{int(pred_val):,}  "
                            f"(Actual: €{int(actual_val):,} | Difference: {sign}€{abs(int(diff)):,})"
                        )
                    except Exception:
                        st.success(f"Predicted Value: €{int(pred_val):,}")
                else:
                    st.success(f"Predicted Market Value: €{int(pred_val):,}")
            else:
                st.info(
                    "Train the ML model in **ML & Clusters** tab to see player-level predictions."
                )

        if p2_row is not None:
            comp_cols = [rating_col, potential_col, age_col, value_col] + demo_attrs[:5]
            comp_cols = [c for c in comp_cols if c and c in df_view.columns]
            compare_df = pd.DataFrame(
                {
                    "Attribute": [c.replace("_", " ").title() for c in comp_cols],
                    p1_row.get(name_col): [p1_row.get(c, "N/A") for c in comp_cols],
                    p2_row.get(name_col): [p2_row.get(c, "N/A") for c in comp_cols],
                }
            )
            st.markdown("#### Head-to-Head Comparison Table")
            st.dataframe(compare_df.set_index("Attribute"))

            if len(comp_cols) >= 3:
                p1_vals = [float(p1_row.get(c, 0)) for c in comp_cols]
                p2_vals = [float(p2_row.get(c, 0)) for c in comp_cols]
                arr = np.vstack([p1_vals, p2_vals])
                scaler = MinMaxScaler()
                scaled = scaler.fit_transform(arr.T).T
                p1s = list(scaled[0]) + [scaled[0][0]]
                p2s = list(scaled[1]) + [scaled[1][0]]
                cats = [c.replace("_", " ").title() for c in comp_cols] + [
                    comp_cols[0].replace("_", " ").title()
                ]
                fig_cmp = go.Figure()
                fig_cmp.add_trace(
                    go.Scatterpolar(
                        r=p1s,
                        theta=cats,
                        fill="toself",
                        name=p1_row.get(name_col),
                    )
                )
                fig_cmp.add_trace(
                    go.Scatterpolar(
                        r=p2s,
                        theta=cats,
                        fill="toself",
                        name=p2_row.get(name_col),
                    )
                )
                fig_cmp.update_layout(
                    polar=dict(radialaxis=dict(visible=True)),
                    showlegend=True,
                    title="Player Comparison Radar",
                )
                st.plotly_chart(fig_cmp, use_container_width=True)
    else:
        st.info("No player names detected or no players after filters.")

# =========================================
# TAB 6 – REPORTS (PDF & EXCEL)
# =========================================
REPORTS_DIR = "reports"


def radar_png_bytes(row, attrs, player_name):
    fig = create_radar_figure(row, attrs, player_name)
    buf = BytesIO()
    try:
        fig.write_image(buf, format="png", engine="kaleido")
        buf.seek(0)
        return buf.getvalue()
    except Exception:
        return b""


def build_pdf_report_bytes(
    p1_row,
    p2_row,
    preview_attrs,
    name_col,
    pos_col,
    nat_col,
    age_col,
    rating_col,
    potential_col,
    value_col,
    df_view_local,
    ml_info=None,
    cluster_counts=None,
    top_similar=None,
    items_per_page=25,
):
    if not reportlab_available:
        raise RuntimeError("reportlab not available. Install via: pip install reportlab")

    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    margin = 40

    # Page 1 – Title + Player 1 radar + summary + ML info
    c.setFont("Helvetica-Bold", 18)
    c.drawString(margin, height - margin, "Impact of Player Transfer — Player Report")
    c.setFont("Helvetica", 10)
    c.drawString(
        margin,
        height - margin - 18,
        f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    )

    y = height - margin - 60

    if p1_row is not None:
        # Radar
        try:
            radar_bytes = radar_png_bytes(p1_row, preview_attrs, p1_row.get(name_col))
            if radar_bytes:
                img = ImageReader(BytesIO(radar_bytes))
                img_w, img_h = 230, 230
                c.drawImage(img, margin, y - img_h, width=img_w, height=img_h, mask="auto")
        except Exception as e:
            c.drawString(margin, y, f"Radar unavailable: {e}")

        tx = margin + 250
        ty = y
        c.setFont("Helvetica-Bold", 12)
        c.drawString(tx, ty, f"{p1_row.get(name_col, 'Player')}")
        c.setFont("Helvetica", 10)
        ty -= 16

        try:
            if pos_col in p1_row.index:
                c.drawString(tx, ty, f"Position: {p1_row.get(pos_col,'N/A')}")
                ty -= 14
            if nat_col in p1_row.index:
                c.drawString(tx, ty, f"Nationality: {p1_row.get(nat_col,'N/A')}")
                ty -= 14
            if age_col in p1_row.index and not pd.isna(p1_row.get(age_col)):
                c.drawString(tx, ty, f"Age: {p1_row.get(age_col)}")
                ty -= 14
            if rating_col in p1_row.index and not pd.isna(p1_row.get(rating_col)):
                c.drawString(tx, ty, f"Overall Rating: {p1_row.get(rating_col)}")
                ty -= 14
            if potential_col in p1_row.index and not pd.isna(p1_row.get(potential_col)):
                c.drawString(tx, ty, f"Potential: {p1_row.get(potential_col)}")
                ty -= 14
            if value_col in p1_row.index and not pd.isna(p1_row.get(value_col)):
                try:
                    c.drawString(
                        tx,
                        ty,
                        f"Market Value: €{int(float(p1_row.get(value_col))):,}",
                    )
                except Exception:
                    c.drawString(tx, ty, f"Market Value: {p1_row.get(value_col)}")
                ty -= 14
        except Exception:
            pass

    # ML summary
    if ml_info:
        ty -= 8
        c.setFont("Helvetica-Bold", 12)
        c.drawString(margin, ty, "ML Model Summary")
        ty -= 14
        c.setFont("Helvetica", 10)
        c.drawString(margin, ty, f"Model: {ml_info.get('model_name', 'N/A')}")
        ty -= 12
        c.drawString(
            margin,
            ty,
            f"R²: {ml_info.get('r2', 0):.3f}  |  MAE: €{int(ml_info.get('mae', 0)):,}",
        )
        ty -= 12
        c.drawString(
            margin,
            ty,
            "Features: " + ", ".join(ml_info.get("features_used", [])),
        )
        ty -= 12
        if "p1_pred" in ml_info and "p1_actual" in ml_info:
            p1_pred = ml_info["p1_pred"]
            p1_act = ml_info["p1_actual"]
            diff = p1_pred - p1_act
            sign = "+" if diff >= 0 else "-"
            c.drawString(
                margin,
                ty,
                f"Player Value: Predicted €{int(p1_pred):,} | Actual €{int(p1_act):,} | Diff {sign}€{abs(int(diff)):,}",
            )

    c.showPage()

    # Page 2 – Head-to-Head (if second player)
    if p2_row is not None and p1_row is not None:
        c.setFont("Helvetica-Bold", 14)
        c.drawString(
            margin,
            height - margin,
            f"Head-to-Head: {p1_row.get(name_col)} vs {p2_row.get(name_col)}",
        )
        y0 = height - margin - 30
        c.setFont("Helvetica", 10)
        comp_cols = [rating_col, potential_col, age_col, value_col] + preview_attrs[:8]
        comp_cols = [
            col
            for col in comp_cols
            if col and col in p1_row.index and col in p2_row.index
        ]

        for col in comp_cols:
            lbl = col.replace("_", " ").title()
            v1 = str(p1_row.get(col, "N/A"))
            v2 = str(p2_row.get(col, "N/A"))
            c.drawString(margin, y0, f"{lbl}: {v1}   |   {v2}")
            y0 -= 14
            if y0 < 80:
                c.showPage()
                y0 = height - margin - 30

        c.showPage()

    # Page 3 – Clusters & Similar players
    c.setFont("Helvetica-Bold", 14)
    c.drawString(margin, height - margin, "Additional Insights")
    y1 = height - margin - 30
    c.setFont("Helvetica", 10)

    if cluster_counts is not None:
        c.drawString(margin, y1, "Cluster counts:")
        y1 -= 14
        for idx, cnt in cluster_counts.items():
            c.drawString(
                margin + 10, y1, f"Cluster {int(idx)}: {int(cnt)} players"
            )
            y1 -= 12
            if y1 < 80:
                c.showPage()
                y1 = height - margin - 30

    if top_similar:
        y1 -= 8
        c.drawString(margin, y1, "Similar players (examples):")
        y1 -= 14
        for name, sims in top_similar.items():
            line = f"{name}: {', '.join(sims)}"
            chunks = simpleSplit(line, "Helvetica", 10, width - 2 * margin)
            for rc in chunks:
                c.drawString(margin + 10, y1, rc)
                y1 -= 12
                if y1 < 80:
                    c.showPage()
                    y1 = height - margin - 30

    c.showPage()

    # Paginated table of filtered data
    try:
        df_to_dump = df_view_local.copy().reset_index(drop=True)
        cols_to_print = df_to_dump.columns.tolist()
        rows = df_to_dump.shape[0]
        per_page = items_per_page
        pages = int(np.ceil(rows / per_page)) if rows > 0 else 0

        for p in range(pages):
            c.setFont("Helvetica-Bold", 12)
            c.drawString(
                margin,
                height - margin,
                f"Filtered Data (page {p+1} of {pages})",
            )
            y2 = height - margin - 24
            c.setFont("Helvetica", 8)

            start = p * per_page
            end = min((p + 1) * per_page, rows)

            header_line = " | ".join(
                [col.replace("_", " ").title() for col in cols_to_print]
            )
            header_chunks = simpleSplit(header_line, "Helvetica", 8, width - 2 * margin)
            for hl in header_chunks:
                c.drawString(margin, y2, hl)
                y2 -= 10
            y2 -= 6

            for i in range(start, end):
                row_data = df_to_dump.iloc[i]
                row_str = " | ".join(
                    [
                        str(row_data[col]) if not pd.isna(row_data[col]) else ""
                        for col in cols_to_print
                    ]
                )
                row_chunks = simpleSplit(row_str, "Helvetica", 8, width - 2 * margin)
                for rc in row_chunks:
                    c.drawString(margin, y2, rc)
                    y2 -= 10
                    if y2 < 60:
                        c.showPage()
                        y2 = height - margin - 24

            c.showPage()
    except Exception:
        pass

    c.save()
    buffer.seek(0)
    return buffer.getvalue()


def build_excel_report_bytes(
    df_view_local,
    p1_row,
    p2_row,
    ml_prediction_info=None,
    feature_importances=None,
    cluster_counts=None,
    extended=True,
):
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
        df_view_local.to_excel(writer, sheet_name="FilteredData", index=False)

        if p1_row is not None:
            p1_df = pd.DataFrame(p1_row).to_frame().T
            p1_df.to_excel(writer, sheet_name="Player1", index=False)

        if p2_row is not None:
            p2_df = pd.DataFrame(p2_row).to_frame().T
            p2_df.to_excel(writer, sheet_name="Player2", index=False)

        if ml_prediction_info:
            pd.DataFrame([ml_prediction_info]).to_excel(
                writer, sheet_name="ML_Info", index=False
            )

        if extended and feature_importances is not None:
            feature_importances.to_excel(
                writer, sheet_name="Feature_Importances", index=False
            )

        if extended and cluster_counts is not None:
            cluster_counts_df = cluster_counts.reset_index()
            cluster_counts_df.columns = ["cluster", "count"]
            cluster_counts_df.to_excel(writer, sheet_name="Clusters", index=False)

        summary_df = pd.DataFrame(
            {
                "generated_on": [datetime.datetime.now().isoformat()],
                "players_in_filtered_view": [len(df_view_local)],
                "model_trained": [model_trained],
                "clusters_run": [cluster_run],
            }
        )
        summary_df.to_excel(writer, sheet_name="Summary", index=False)

        writer.save()
    buf.seek(0)
    return buf.getvalue()


with tab_reports:
    st.markdown("### 🧾 Generate Final Report – PDF & Excel")

    players_for_compare = (
        df_view[name_col].dropna().unique().tolist()
        if name_col and name_col in df_view.columns
        else []
    )

    report_player = None
    if players_for_compare:
        report_player = st.selectbox(
            "Primary player for report (Player 1)", players_for_compare, index=0
        )

    include_player2 = False
    report_player2 = None
    if players_for_compare:
        include_player2 = st.checkbox("Include Player 2 comparison in report", value=False)
        if include_player2:
            report_player2 = st.selectbox(
                "Pick Player 2", ["None"] + players_for_compare, index=0
            )
            if report_player2 == "None":
                report_player2 = None

    report_pdf = st.checkbox("Include PDF report", value=True)
    report_excel = st.checkbox("Include Excel (.xlsx) report", value=True)
    extended_excel = st.checkbox(
        "Extended Excel (Feature Importances, Clusters, Summary)", value=True
    )
    save_server = st.checkbox("Also save on server (reports/ folder)", value=False)

    report_filename_base = (
        f"Player_Report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )

    if save_server and not os.path.exists(REPORTS_DIR):
        try:
            os.makedirs(REPORTS_DIR, exist_ok=True)
        except Exception:
            st.warning("Could not create 'reports/' directory on server.")

    if st.button("Generate final report (PDF / Excel)"):
        if not report_pdf and not report_excel:
            st.warning("Select at least one export format (PDF and/or Excel).")
        else:
            p1_row_for_report = None
            p2_row_for_report = None

            if report_player and name_col and name_col in df_view.columns:
                if report_player in df_view[name_col].values:
                    p1_row_for_report = df_view[df_view[name_col] == report_player].iloc[0]
                else:
                    st.warning("Primary player not in filtered view.")

            if report_player2 and name_col and name_col in df_view.columns:
                if report_player2 in df_view[name_col].values:
                    p2_row_for_report = df_view[df_view[name_col] == report_player2].iloc[0]
                else:
                    st.warning("Second player not in filtered view.")

            # ML info
            ml_info = None
            if (
                model_trained
                and "ml_model" in st.session_state
                and "ml_features" in st.session_state
                and value_col
                and value_col in df_view.columns
            ):
                model = st.session_state["ml_model"]
                features = st.session_state["ml_features"]

                try:
                    df_ml_local = df_view.dropna(subset=[value_col]).copy()
                    df_ml_local[value_col] = pd.to_numeric(
                        df_ml_local[value_col], errors="coerce"
                    )
                    df_ml_local = df_ml_local.dropna(subset=[value_col])

                    if df_ml_local.shape[0] >= 10:
                        Xloc = df_ml_local[features].fillna(0).astype(float)
                        yloc = df_ml_local[value_col].astype(float)
                        y_pred_loc = model.predict(Xloc)
                        r2_loc = r2_score(yloc, y_pred_loc)
                        mae_loc = mean_absolute_error(yloc, y_pred_loc)
                    else:
                        r2_loc, mae_loc = 0.0, 0.0
                except Exception:
                    r2_loc, mae_loc = 0.0, 0.0

                ml_info = {
                    "model_name": type(model).__name__,
                    "features_used": features,
                    "r2": r2_loc,
                    "mae": mae_loc,
                }

                # predicted vs actual for report player
                if p1_row_for_report is not None:
                    try:
                        x_values = [
                            float(p1_row_for_report.get(f, 0))
                            if f in p1_row_for_report.index
                            and not pd.isna(p1_row_for_report.get(f))
                            else 0.0
                            for f in features
                        ]
                        p1_pred_val = model.predict(
                            np.array(x_values).reshape(1, -1)
                        )[0]
                        if (
                            value_col in p1_row_for_report.index
                            and not pd.isna(p1_row_for_report.get(value_col))
                        ):
                            p1_act_val = float(p1_row_for_report.get(value_col))
                            ml_info["p1_pred"] = p1_pred_val
                            ml_info["p1_actual"] = p1_act_val
                    except Exception:
                        pass

            fi_copy = (
                feature_importances_df.copy()
                if feature_importances_df is not None
                else None
            )
            top_sim_sample = dict(top_similar_cache) if top_similar_cache else {}

            pdf_bytes = None
            if report_pdf:
                if not reportlab_available:
                    st.warning("PDF export requires reportlab (pip install reportlab).")
                else:
                    try:
                        p1_for_build = (
                            p1_row_for_report
                            if p1_row_for_report is not None
                            else (df_view.iloc[0] if len(df_view) > 0 else None)
                        )
                        pdf_bytes = build_pdf_report_bytes(
                            p1_for_build,
                            p2_row_for_report,
                            demo_attrs,
                            name_col,
                            pos_col,
                            nat_col,
                            age_col,
                            rating_col,
                            potential_col,
                            value_col,
                            df_view,
                            ml_info,
                            cluster_counts,
                            top_sim_sample,
                        )
                    except Exception as e:
                        st.error(f"Failed to build PDF: {e}")
                        pdf_bytes = None

            excel_bytes = None
            if report_excel:
                try:
                    excel_bytes = build_excel_report_bytes(
                        df_view,
                        p1_row_for_report,
                        p2_row_for_report,
                        ml_info,
                        fi_copy,
                        cluster_counts,
                        extended=extended_excel,
                    )
                except Exception as e:
                    st.error(f"Failed to build Excel: {e}")
                    excel_bytes = None

            saved_paths = []
            if save_server:
                if not os.path.exists(REPORTS_DIR):
                    try:
                        os.makedirs(REPORTS_DIR, exist_ok=True)
                    except Exception:
                        st.warning("Could not create 'reports/' directory.")
                if pdf_bytes:
                    pdf_path = os.path.join(REPORTS_DIR, f"{report_filename_base}.pdf")
                    try:
                        with open(pdf_path, "wb") as f:
                            f.write(pdf_bytes)
                        saved_paths.append(pdf_path)
                    except Exception as e:
                        st.warning(f"Failed to save PDF on server: {e}")
                if excel_bytes:
                    xls_path = os.path.join(REPORTS_DIR, f"{report_filename_base}.xlsx")
                    try:
                        with open(xls_path, "wb") as f:
                            f.write(excel_bytes)
                        saved_paths.append(xls_path)
                    except Exception as e:
                        st.warning(f"Failed to save Excel on server: {e}")

            if pdf_bytes:
                st.success("✅ PDF report generated.")
                st.download_button(
                    "📄 Download Report (PDF)",
                    data=pdf_bytes,
                    file_name=f"{report_filename_base}.pdf",
                    mime="application/pdf",
                )
            if excel_bytes:
                st.success("✅ Excel report generated.")
                st.download_button(
                    "📥 Download Report (Excel)",
                    data=excel_bytes,
                    file_name=f"{report_filename_base}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )

            if save_server and saved_paths:
                st.info("Reports saved on server paths:")
                for p in saved_paths:
                    st.write(f"- {p}")

st.markdown("---")
st.markdown(
    '<div class="footer">📊 Impact of Player Transfer on Team Performance in European Football Leagues — Final Year Dashboard</div>',
    unsafe_allow_html=True,
)
