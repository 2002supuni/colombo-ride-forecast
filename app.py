# ═══════════════════════════════════════════════════════════════════
# app.py — Colombo Ride-Hailing Demand Forecast Web App
#
# What Streamlit is:
#   Streamlit turns a Python script into a web app automatically.
#   Every time a user clicks something, the script reruns top-to-bottom.
#   @st.cache_resource means "run this once, reuse the result forever".
#
# Run locally:  streamlit run app.py
# Deploy:       Push to GitHub, connect to Streamlit Cloud
# ═══════════════════════════════════════════════════════════════════

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os, math, random, warnings
from datetime import datetime, timedelta, time as dtime
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ───────────────────────────────────────────────────────────────────
# PAGE CONFIG — must be the very first Streamlit call in the file
# ───────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Colombo Ride Demand",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ───────────────────────────────────────────────────────────────────
# CUSTOM CSS — small styling tweaks
# st.markdown with unsafe_allow_html=True lets us inject CSS
# ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1rem;
        color: #666;
        margin-top: 0;
        margin-bottom: 2rem;
    }
    .surge-high   { background:#fde8e8; border-left:4px solid #e53e3e; padding:12px 16px; border-radius:8px; }
    .surge-medium { background:#fef3cd; border-left:4px solid #d69e2e; padding:12px 16px; border-radius:8px; }
    .surge-low    { background:#e8f5e9; border-left:4px solid #38a169; padding:12px 16px; border-radius:8px; }
    .info-box     { background:#e8f4fd; border-left:4px solid #3182ce; padding:12px 16px; border-radius:8px; margin:8px 0; }
    .metric-card  { background:#f8f9fa; padding:16px; border-radius:10px; text-align:center; border:1px solid #e0e0e0; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { padding: 8px 20px; border-radius: 8px 8px 0 0; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# CONSTANTS — same as the Colab notebook
# ═══════════════════════════════════════════════════════════════════

ZONES = [
    {"id": "z01", "name": "Fort",           "lat":  6.9344, "lon": 79.8428, "base_demand": 18},
    {"id": "z02", "name": "Pettah",         "lat":  6.9368, "lon": 79.8507, "base_demand": 15},
    {"id": "z03", "name": "Kollupitiya",    "lat":  6.9147, "lon": 79.8498, "base_demand": 14},
    {"id": "z04", "name": "Bambalapitiya",  "lat":  6.8983, "lon": 79.8553, "base_demand": 12},
    {"id": "z05", "name": "Wellawatte",     "lat":  6.8788, "lon": 79.8617, "base_demand": 10},
    {"id": "z06", "name": "Dehiwala",       "lat":  6.8523, "lon": 79.8652, "base_demand":  9},
    {"id": "z07", "name": "Nugegoda",       "lat":  6.8728, "lon": 79.8893, "base_demand": 11},
    {"id": "z08", "name": "Maharagama",     "lat":  6.8483, "lon": 79.9278, "base_demand":  8},
    {"id": "z09", "name": "Borella",        "lat":  6.9147, "lon": 79.8779, "base_demand": 10},
    {"id": "z10", "name": "Narahenpita",    "lat":  6.8983, "lon": 79.8779, "base_demand":  9},
    {"id": "z11", "name": "Rajagiriya",     "lat":  6.9065, "lon": 79.9003, "base_demand": 10},
    {"id": "z12", "name": "Battaramulla",   "lat":  6.9065, "lon": 79.9278, "base_demand":  8},
    {"id": "z13", "name": "Kotte",          "lat":  6.8901, "lon": 79.9003, "base_demand":  7},
    {"id": "z14", "name": "Kelaniya",       "lat":  7.0003, "lon": 79.9203, "base_demand":  7},
    {"id": "z15", "name": "Wattala",        "lat":  6.9836, "lon": 79.8878, "base_demand":  6},
    {"id": "z16", "name": "Moratuwa",       "lat":  6.7728, "lon": 79.8817, "base_demand":  8},
    {"id": "z17", "name": "Kaduwela",       "lat":  6.9328, "lon": 79.9603, "base_demand":  6},
    {"id": "z18", "name": "Athurugiriya",   "lat":  6.8728, "lon": 79.9753, "base_demand":  5},
    {"id": "z19", "name": "Piliyandala",    "lat":  6.8003, "lon": 79.9228, "base_demand":  7},
    {"id": "z20", "name": "Airport (BIA)",  "lat":  7.1807, "lon": 79.8839, "base_demand":  9},
]
ZONE_MAP   = {z["id"]: z for z in ZONES}
ZONE_NAMES = {z["id"]: z["name"] for z in ZONES}

HOUR_PROFILE = {
     0:0.15, 1:0.08, 2:0.05, 3:0.04, 4:0.05, 5:0.12,
     6:0.55, 7:1.40, 8:1.80, 9:1.20,10:0.85,11:0.90,
    12:1.10,13:0.95,14:0.80,15:0.90,16:1.20,17:1.75,
    18:1.90,19:1.50,20:1.20,21:0.90,22:0.60,23:0.35,
}
DOW_PROFILE = {0:1.00,1:1.00,2:1.05,3:1.05,4:1.10,5:0.85,6:0.70}

WEATHER_STATES = [
    ("clear",         0.50, 1.00),
    ("partly_cloudy", 0.25, 0.98),
    ("overcast",      0.10, 1.05),
    ("light_rain",    0.08, 1.25),
    ("heavy_rain",    0.04, 1.45),
    ("storm",         0.03, 0.60),
]
WEATHER_MULT  = {n: m for n, p, m in WEATHER_STATES}
WEATHER_PROBS = [p for n, p, m in WEATHER_STATES]
WEATHER_NAMES = [n for n, p, m in WEATHER_STATES]
WEATHER_CATS  = ["clear","partly_cloudy","overcast","light_rain","heavy_rain","storm"]

WEATHER_EMOJI = {
    "clear": "☀️ Clear",
    "partly_cloudy": "⛅ Partly cloudy",
    "overcast": "☁️ Overcast",
    "light_rain": "🌧️ Light rain",
    "heavy_rain": "⛈️ Heavy rain",
    "storm": "🌪️ Storm",
}

EVENTS = [
    {"name": "Cricket match",  "zones": ["z01","z09"],       "multiplier": 2.2},
    {"name": "Concert",        "zones": ["z03","z04"],       "multiplier": 1.9},
    {"name": "Public holiday", "zones": ["z01","z02","z20"], "multiplier": 0.5},
    {"name": "School exam",    "zones": ["z07","z08","z11"], "multiplier": 1.4},
    {"name": "Night market",   "zones": ["z02","z03"],       "multiplier": 1.6},
    {"name": "Airport surge",  "zones": ["z20"],             "multiplier": 2.5},
]
LAGS    = [1, 2, 4, 8, 96]
WINDOWS = [4, 16]

FEATURE_COLS = (
    ["hour_sin","hour_cos","dow_sin","dow_cos",
     "slot_sin","slot_cos","is_weekend","zone_enc",
     "supply_lag1","surge_lag1"]
    + [f"weather_{c}" for c in WEATHER_CATS]
    + [f"lag_{l}" for l in LAGS]
    + [f"roll_mean_{w}" for w in WINDOWS]
    + [f"roll_std_{w}"  for w in WINDOWS]
)


# ═══════════════════════════════════════════════════════════════════
# DATA GENERATION
# (Same logic as Colab notebook — copied here to be self-contained)
# ═══════════════════════════════════════════════════════════════════

def _build_weather_timeline(n):
    result, current, change_at = [], np.random.choice(WEATHER_NAMES, p=WEATHER_PROBS), 0
    for i in range(n):
        if i >= change_at:
            current  = np.random.choice(WEATHER_NAMES, p=WEATHER_PROBS)
            change_at = i + np.random.randint(12, 25)
        result.append(current)
    return result

def _build_event_calendar(dates):
    return {d: (random.choice(EVENTS) if random.random() < 0.25 else None) for d in dates}

def generate_data(days=90):
    np.random.seed(42); random.seed(42)
    start = datetime(2024, 6, 1)
    timestamps = pd.date_range(start, start + timedelta(days=days), freq="15min", inclusive="left")
    weather_seq   = _build_weather_timeline(len(timestamps))
    event_cal     = _build_event_calendar(sorted({ts.date() for ts in timestamps}))
    rows = []
    for zone in ZONES:
        zid, base = zone["id"], zone["base_demand"]
        for i, ts in enumerate(timestamps):
            h, dow, w = ts.hour, ts.dayofweek, weather_seq[i]
            ev = event_cal.get(ts.date())
            mult = HOUR_PROFILE[h] * DOW_PROFILE[dow] * WEATHER_MULT[w]
            if ev and zid in ev["zones"]: mult *= ev["multiplier"]
            if zid == "z20" and h in (5,6,21,22,23): mult *= 1.6
            demand = int(np.random.poisson(max(base*mult, 0.1)))
            supply = max(0, int(demand*(np.random.uniform(0.70,0.95) if mult>1.2 else np.random.uniform(0.90,1.20))+np.random.normal(0,1)))
            rows.append({"timestamp":ts,"zone_id":zid,"zone_name":zone["name"],
                         "demand":demand,"supply":supply,"weather":w,
                         "hour":h,"dow":dow,"is_weekend":int(dow>=5),
                         "event":ev["name"] if ev and zid in ev["zones"] else None})
    df = pd.DataFrame(rows)
    df["surge_ratio"] = (df["demand"]/df["supply"].replace(0,1)).round(3)
    return df


# ═══════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════

def build_features(df):
    df = df.sort_values(["zone_id","timestamp"]).copy()
    for col, period in [("hour",24),("dow",7)]:
        angle = 2*np.pi*df[col]/period
        df[f"{col}_sin"] = np.sin(angle)
        df[f"{col}_cos"] = np.cos(angle)
    df["slot"] = df["hour"]*4 + df["timestamp"].dt.minute//15
    angle = 2*np.pi*df["slot"]/96
    df["slot_sin"] = np.sin(angle); df["slot_cos"] = np.cos(angle)
    grp = df.groupby("zone_id")["demand"]
    for lag in LAGS:
        df[f"lag_{lag}"] = grp.shift(lag)
    gs = grp.shift(1)
    for w in WINDOWS:
        df[f"roll_mean_{w}"] = gs.transform(lambda s: s.rolling(w,min_periods=1).mean())
        df[f"roll_std_{w}"]  = gs.transform(lambda s: s.rolling(w,min_periods=1).std().fillna(0))
    for cat in WEATHER_CATS:
        df[f"weather_{cat}"] = (df["weather"]==cat).astype(int)
    le = LabelEncoder()
    df["zone_enc"] = le.fit_transform(df["zone_id"])
    df["supply_lag1"] = df.groupby("zone_id")["supply"].shift(1)
    df["surge_lag1"]  = df.groupby("zone_id")["surge_ratio"].shift(1)
    return df.dropna(subset=["lag_96"]).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════
# MODEL TRAINING
# @st.cache_resource is the KEY Streamlit concept here:
#   - First visitor: runs the function (takes ~30 seconds)
#   - Every visitor after: gets the cached result instantly
#   - The model is trained ONCE, shared by all users
# ═══════════════════════════════════════════════════════════════════

@st.cache_resource
def load_model():
    """
    Train and return the XGBoost model.
    @st.cache_resource means this only runs ONCE per app session.
    All subsequent calls instantly return the cached model.
    """
    np.random.seed(42); random.seed(42)

    # Generate and prepare data
    df      = generate_data(days=90)
    feat_df = build_features(df)

    # Train/validate split (70 days train, 20 days validate)
    cutoff = feat_df["timestamp"].min() + pd.Timedelta(days=70)
    train  = feat_df[feat_df["timestamp"] < cutoff]
    val    = feat_df[(feat_df["timestamp"] >= cutoff) &
                     (feat_df["timestamp"] <  cutoff + pd.Timedelta(days=20))]

    X_tr, y_tr = train[FEATURE_COLS], train["demand"]
    X_va, y_va = val[FEATURE_COLS],   val["demand"]

    model = XGBRegressor(
        n_estimators=600, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
        objective="count:poisson", random_state=42, n_jobs=-1,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

    preds = np.maximum(model.predict(X_va), 0)
    mae   = mean_absolute_error(y_va, preds)
    rmse  = np.sqrt(mean_squared_error(y_va, preds))

    # Per-zone metrics
    zone_metrics = {}
    for zid in val["zone_id"].unique():
        m  = val["zone_id"] == zid
        zm = mean_absolute_error(y_va[m], preds[m.values])
        zone_metrics[zid] = round(zm, 2)

    # Feature importances
    feat_imp = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)

    return model, mae, rmse, zone_metrics, feat_imp, feat_df


# ═══════════════════════════════════════════════════════════════════
# PREDICTION FUNCTION
# ═══════════════════════════════════════════════════════════════════

def predict(model, zone_id, ts, weather):
    """Build a feature row and get a prediction from the XGBoost model."""
    ft   = ts + timedelta(minutes=15)      # Forecast time = now + 15 min
    zone = ZONE_MAP[zone_id]
    base = zone["base_demand"]
    h, dow = ft.hour, ft.weekday()
    slot    = h*4 + ft.minute//15
    wmult   = WEATHER_MULT.get(weather, 1.0)
    est     = base * HOUR_PROFILE[h] * DOW_PROFILE[dow] * wmult

    row = {
        "hour_sin": math.sin(2*math.pi*h/24),  "hour_cos": math.cos(2*math.pi*h/24),
        "dow_sin":  math.sin(2*math.pi*dow/7), "dow_cos":  math.cos(2*math.pi*dow/7),
        "slot_sin": math.sin(2*math.pi*slot/96),"slot_cos": math.cos(2*math.pi*slot/96),
        "is_weekend": int(dow>=5), "zone_enc": int(zone_id[1:])-1,
        "supply_lag1": est*0.9, "surge_lag1": 1.1,
        **{f"weather_{c}": int(c==weather) for c in WEATHER_CATS},
    }
    for lag in LAGS:
        pt = ft - timedelta(minutes=lag*15)
        row[f"lag_{lag}"] = base * HOUR_PROFILE[pt.hour] * DOW_PROFILE[pt.weekday()] * wmult
    row["roll_mean_4"] = est; row["roll_mean_16"] = est*0.95
    row["roll_std_4"]  = est*0.15; row["roll_std_16"]  = est*0.18

    X   = pd.DataFrame([row])[FEATURE_COLS]
    raw = float(model.predict(X)[0])
    pred = max(round(raw, 1), 0)
    std  = pred * 0.18
    lower = max(round(pred - 1.28*std, 1), 0)
    upper = round(pred + 1.28*std, 1)
    ratio = pred / max(base, 1)
    surge = "HIGH" if ratio>=1.6 else "MEDIUM" if ratio>=1.2 else "LOW"
    return {"predicted": pred, "lower": lower, "upper": upper,
            "surge": surge, "forecast_time": ft, "base": base}

def predict_all(model, ts, weather):
    """Predict demand for all 20 zones at a given time."""
    rows = []
    for zone in ZONES:
        r = predict(model, zone["id"], ts, weather)
        rows.append({"zone_id": zone["id"], "name": zone["name"],
                     "demand": r["predicted"], "surge": r["surge"],
                     "lat": zone["lat"], "lon": zone["lon"]})
    return pd.DataFrame(rows).sort_values("demand", ascending=False)


# ═══════════════════════════════════════════════════════════════════
# HELPER: Draw the all-zone bar chart
# ═══════════════════════════════════════════════════════════════════

def zone_barchart(snap_df):
    """Draw a horizontal bar chart of demand across all zones."""
    surge_color = {"HIGH": "#e53e3e", "MEDIUM": "#d69e2e", "LOW": "#38a169"}
    colors = [surge_color[s] for s in snap_df["surge"]]

    fig, ax = plt.subplots(figsize=(9, 7))
    bars = ax.barh(snap_df["name"], snap_df["demand"], color=colors, alpha=0.85, edgecolor="white")

    ax.set_xlabel("Predicted rides in next 15 min", fontsize=11)
    ax.set_title("All-Zone Demand Snapshot", fontsize=13, fontweight="bold", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.25)

    for bar, val in zip(bars, snap_df["demand"]):
        ax.text(bar.get_width()+0.3, bar.get_y()+bar.get_height()/2,
                f"{val:.0f}", va="center", fontsize=9)

    legend = [
        mpatches.Patch(color="#e53e3e", label="HIGH surge"),
        mpatches.Patch(color="#d69e2e", label="MEDIUM surge"),
        mpatches.Patch(color="#38a169", label="LOW surge"),
    ]
    ax.legend(handles=legend, loc="lower right", framealpha=0.7, fontsize=9)
    plt.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════
# UI — HEADER
# ═══════════════════════════════════════════════════════════════════

st.markdown('<p class="main-header">🚗 Colombo Ride Demand Forecast</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Predict ride demand 15 minutes ahead across 20 Colombo zones</p>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# LOAD MODEL (with loading spinner so users know it is working)
# st.spinner shows a spinning animation while code inside it runs
# ═══════════════════════════════════════════════════════════════════

with st.spinner("Training forecasting model on 90 days of Colombo trip data... (~30 seconds on first load)"):
    model, mae, rmse, zone_metrics, feat_imp, feat_df = load_model()


# ═══════════════════════════════════════════════════════════════════
# SIDEBAR — user inputs
# Everything inside `with st.sidebar:` appears in the left panel
# ═══════════════════════════════════════════════════════════════════

with st.sidebar:
    st.header("Forecast Settings")

    # Zone selector
    # st.selectbox shows a dropdown menu
    zone_options = {f"{z['name']} ({z['id']})": z["id"] for z in ZONES}
    selected_zone_label = st.selectbox("Select zone", list(zone_options.keys()), index=0)
    selected_zone_id    = zone_options[selected_zone_label]

    st.divider()

    # Date and time inputs
    selected_date = st.date_input("Date", value=datetime(2024, 8, 19).date())
    selected_time = st.time_input("Time (this is 'now')", value=dtime(7, 45))

    st.divider()

    # Weather selector with emoji labels
    weather_options = list(WEATHER_EMOJI.keys())
    weather_labels  = list(WEATHER_EMOJI.values())
    weather_idx     = st.selectbox("Current weather", range(len(weather_labels)),
                                   format_func=lambda i: weather_labels[i])
    selected_weather = weather_options[weather_idx]

    st.divider()

    # Predict button — st.button returns True when clicked
    predict_clicked = st.button("Predict demand", type="primary", use_container_width=True)

    st.divider()
    st.caption("Model: XGBoost | Horizon: 15 min | Zones: 20 | Data: 90 days synthetic")


# ═══════════════════════════════════════════════════════════════════
# MAIN AREA — three tabs
# st.tabs creates a tabbed interface
# ═══════════════════════════════════════════════════════════════════

tab1, tab2, tab3 = st.tabs(["Single Zone Forecast", "All-Zone Snapshot", "Model Info"])


# ─────────────────────────────────────────────────────────────────
# TAB 1: Single Zone Forecast
# ─────────────────────────────────────────────────────────────────
with tab1:
    # Combine date and time into a datetime object
    now = datetime.combine(selected_date, selected_time)
    zone_info = ZONE_MAP[selected_zone_id]

    # Always show the zone card header
    st.subheader(f"Forecast for {zone_info['name']}")
    st.caption(f"Predicting demand at {(now + timedelta(minutes=15)).strftime('%H:%M')} "
               f"(15 min after {now.strftime('%H:%M')})")

    if predict_clicked:
        # Run prediction
        result = predict(model, selected_zone_id, now, selected_weather)

        # ── Three metric cards side by side ──────────────────────
        # st.columns splits the screen into equal columns
        col1, col2, col3 = st.columns(3)

        with col1:
            # st.metric shows a big number with a label
            st.metric(
                label="Predicted demand",
                value=f"{result['predicted']:.0f} rides",
                delta=f"Base: {result['base']} rides"
            )

        with col2:
            st.metric(
                label="80% confidence range",
                value=f"{result['lower']:.0f} – {result['upper']:.0f}",
                delta="rides in next 15 min"
            )

        with col3:
            ratio = result["predicted"] / max(result["base"], 1)
            st.metric(
                label="Demand vs normal",
                value=f"{ratio:.1f}×",
                delta="normal level"
            )

        st.divider()

        # ── Surge risk card ───────────────────────────────────────
        surge = result["surge"]
        if surge == "HIGH":
            st.markdown(f"""
            <div class="surge-high">
                <strong>🔴 HIGH surge risk</strong><br>
                Predicted demand is {ratio:.1f}× above normal.
                Drivers: position in {zone_info['name']} now.
                Riders: expect higher prices in 15 minutes.
            </div>""", unsafe_allow_html=True)
        elif surge == "MEDIUM":
            st.markdown(f"""
            <div class="surge-medium">
                <strong>🟡 MEDIUM surge risk</strong><br>
                Predicted demand is {ratio:.1f}× above normal.
                Demand is elevated but manageable.
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="surge-low">
                <strong>🟢 LOW surge risk</strong><br>
                Demand is {ratio:.1f}× of normal. Balanced supply and demand expected.
            </div>""", unsafe_allow_html=True)

        st.divider()

        # ── Context information ───────────────────────────────────
        st.subheader("Context")
        col_a, col_b, col_c = st.columns(3)
        col_a.info(f"**Zone:** {zone_info['name']}\n\n**Base demand:** {zone_info['base']} rides/slot")
        col_b.info(f"**Time:** {now.strftime('%A %H:%M')}\n\n**Weather:** {WEATHER_EMOJI[selected_weather]}")
        col_c.info(f"**Forecast for:** {result['forecast_time'].strftime('%H:%M')}\n\n**Model:** XGBoost")

    else:
        # Show instructions when no prediction has been made yet
        st.markdown("""
        <div class="info-box">
            <strong>How to use:</strong><br>
            1. Select a zone in the sidebar<br>
            2. Set the date and time (this represents "now")<br>
            3. Select the current weather<br>
            4. Click <strong>Predict demand</strong>
        </div>
        """, unsafe_allow_html=True)

        # Show a preview demand chart for the selected zone
        st.subheader(f"Historical demand pattern — {zone_info['name']}")
        zone_hourly = (feat_df[feat_df["zone_id"]==selected_zone_id]
                       .groupby("hour")["demand"].mean().reset_index())
        fig2, ax2 = plt.subplots(figsize=(9, 3.5))
        colors2 = ["#e53e3e" if h in (7,8,17,18) else "#4299e1" for h in zone_hourly["hour"]]
        ax2.bar(zone_hourly["hour"], zone_hourly["demand"], color=colors2, alpha=0.8, edgecolor="white")
        ax2.set_xlabel("Hour of day"); ax2.set_ylabel("Avg rides per 15-min slot")
        ax2.set_title(f"Average demand by hour — {zone_info['name']} (red = rush hours)")
        ax2.set_xticks(range(0,24,2)); ax2.grid(axis="y", alpha=0.25)
        ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig2)


# ─────────────────────────────────────────────────────────────────
# TAB 2: All-Zone Snapshot
# ─────────────────────────────────────────────────────────────────
with tab2:
    now2 = datetime.combine(selected_date, selected_time)
    st.subheader(f"All-Zone Demand Snapshot")
    st.caption(f"Predicted demand at {(now2+timedelta(minutes=15)).strftime('%H:%M')} "
               f"— {selected_date.strftime('%A %d %b')} — {WEATHER_EMOJI[selected_weather]}")

    with st.spinner("Computing predictions for all 20 zones..."):
        snap = predict_all(model, now2, selected_weather)

    # Show chart
    st.pyplot(zone_barchart(snap))

    st.divider()

    # Show table below chart
    st.subheader("Full results table")
    display_df = snap[["name","demand","surge"]].copy()
    display_df.columns = ["Zone", "Predicted rides (15 min)", "Surge risk"]
    display_df.index = range(1, len(display_df)+1)
    st.dataframe(display_df, use_container_width=True)


# ─────────────────────────────────────────────────────────────────
# TAB 3: Model Info
# ─────────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Model Performance")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h2 style="margin:0;color:#3182ce">{mae:.2f}</h2>
            <p style="margin:4px 0 0;color:#666">MAE — Mean Absolute Error</p>
            <small style="color:#999">Average error in rides per 15-min slot</small>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h2 style="margin:0;color:#805ad5">{rmse:.2f}</h2>
            <p style="margin:4px 0 0;color:#666">RMSE — Root Mean Squared Error</p>
            <small style="color:#999">Penalises big mistakes more than MAE</small>
        </div>""", unsafe_allow_html=True)

    st.divider()

    # Feature importance chart
    st.subheader("Feature Importance — What the model pays attention to")
    top_feats = feat_imp.head(15)
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    colors3 = ["#e53e3e" if "lag" in n or "roll" in n
                else "#4299e1" if "weather" in n
                else "#38a169" for n in top_feats.index]
    ax3.barh(top_feats.index[::-1], top_feats.values[::-1], color=colors3[::-1], alpha=0.85)
    ax3.set_xlabel("Importance score")
    ax3.set_title("Top 15 most important features")
    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)
    ax3.grid(axis="x", alpha=0.25)
    red  = mpatches.Patch(color="#e53e3e", label="Lag / rolling (past demand)")
    blue = mpatches.Patch(color="#4299e1", label="Weather")
    grn  = mpatches.Patch(color="#38a169", label="Time / zone")
    ax3.legend(handles=[red,blue,grn], loc="lower right", fontsize=9, framealpha=0.7)
    plt.tight_layout()
    st.pyplot(fig3)

    st.divider()

    # Per-zone MAE table
    st.subheader("Per-Zone Validation MAE")
    zone_mae_df = pd.DataFrame([
        {"Zone": ZONE_MAP[zid]["name"], "MAE": mae_val}
        for zid, mae_val in sorted(zone_metrics.items(), key=lambda x: x[1])
    ])
    zone_mae_df.index = range(1, len(zone_mae_df)+1)
    st.dataframe(zone_mae_df, use_container_width=True)

    st.divider()
    st.subheader("About this model")
    st.markdown("""
    | Setting | Value |
    |---------|-------|
    | Algorithm | XGBoost (gradient boosting) |
    | Trees | 600 decision trees |
    | Forecast horizon | 15 minutes ahead |
    | Training data | 70 days × 20 zones = 134,400 slots |
    | Features | 25 (lags, rolling stats, time encoding, weather) |
    | Target | Ride count per 15-min slot (Poisson objective) |
    | Zones | 20 Colombo neighbourhoods |
    """)
