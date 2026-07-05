"""
Walmart Weekly Sales Predictor
================================
Model  : XGBRegressor (1000 trees, depth=7, lr=0.1)
Author : Rathore · Shukla · Parashar

Run:
    pip install streamlit xgboost joblib numpy plotly
    streamlit run app.py
"""

import joblib
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from datetime import date

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Walmart Sales Predictor",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model(path="model_pro.pkl"):
    return joblib.load(path)

try:
    model = load_model()
    MODEL_OK = True
except FileNotFoundError:
    MODEL_OK = False

FEATURES = ["Store","Holiday_Flag","Temperature",
            "Fuel_Price","CPI","Unemployment",
            "Day","Month","Year","Week"]

# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@300;400;600;700;800&family=Barlow:ital,wght@0,300;0,400;0,500;1,300&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Barlow', sans-serif !important;
    background: #080C10 !important;
    color: #DDE3EC !important;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 !important; max-width: 100% !important; }

input[type="number"] {
    background: #0F161F !important;
    border: 1px solid #1E2D3D !important;
    border-radius: 4px !important;
    color: #DDE3EC !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.88rem !important;
}
input[type="number"]:focus {
    border-color: #00E5A0 !important;
    box-shadow: 0 0 0 2px rgba(0,229,160,0.12) !important;
}
.stSelectbox > div > div {
    background: #0F161F !important;
    border: 1px solid #1E2D3D !important;
    color: #DDE3EC !important;
}
.stDateInput input {
    background: #0F161F !important;
    border: 1px solid #1E2D3D !important;
    color: #DDE3EC !important;
}
.stNumberInput label, .stDateInput label,
.stSelectbox label, .stRadio label {
    font-family: 'Barlow Condensed', sans-serif !important;
    font-size: 0.7rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    color: #4A6A80 !important;
}
.stRadio > div { flex-direction: row !important; gap: 12px !important; }
.stRadio > div > label {
    background: #0F161F !important;
    border: 1px solid #1E2D3D !important;
    border-radius: 4px !important;
    padding: 6px 16px !important;
    font-size: 0.82rem !important;
    color: #8AA0B0 !important;
    cursor: pointer !important;
    transition: all 0.15s !important;
}
.stButton > button {
    font-family: 'Barlow Condensed', sans-serif !important;
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.16em !important;
    text-transform: uppercase !important;
    background: #00E5A0 !important;
    color: #040810 !important;
    border: none !important;
    border-radius: 4px !important;
    padding: 0.8rem 2rem !important;
    width: 100% !important;
    transition: opacity 0.15s, transform 0.1s !important;
}
.stButton > button:hover { opacity: 0.88 !important; transform: translateY(-1px) !important; }
.stButton > button:active { transform: translateY(0) !important; }
[data-testid="stExpander"] {
    background: #0A1018 !important;
    border: 1px solid #1E2D3D !important;
    border-radius: 6px !important;
}
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid #1A2A38 !important;
    gap: 0 !important;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'Barlow Condensed', sans-serif !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    color: #2A4A60 !important;
    background: transparent !important;
    border: none !important;
    padding: 0.55rem 1.4rem !important;
}
.stTabs [aria-selected="true"] {
    color: #00E5A0 !important;
    border-bottom: 2px solid #00E5A0 !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div style="background:#0A1018;border-bottom:1px solid #1A2A38;
            padding:1.1rem 2.5rem 0.9rem;display:flex;align-items:center;gap:1.4rem;">
  <div style="width:40px;height:40px;background:#00E5A0;border-radius:3px;
              display:flex;align-items:center;justify-content:center;font-size:1.3rem;">🛒</div>
  <div>
    <div style="font-family:'Barlow Condensed',sans-serif;font-size:1.55rem;font-weight:800;
                letter-spacing:0.04em;color:#F0F5FF;line-height:1.05;">
      WALMART WEEKLY SALES PREDICTOR
    </div>
    <div style="font-family:'Barlow',sans-serif;font-size:0.78rem;color:#3A5A70;
                letter-spacing:0.06em;margin-top:1px;">
      XGBoost · 1,000 Trees · R² 0.97+ · Rathore &nbsp;·&nbsp; Shukla &nbsp;·&nbsp; Parashar
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

if not MODEL_OK:
    st.markdown("""
    <div style="margin:3rem 2.5rem;padding:1.5rem 2rem;background:#12090A;
                border:1px solid #5C1A1A;border-radius:6px;">
      <div style="font-family:'Barlow Condensed',sans-serif;font-size:1.1rem;
                  font-weight:700;color:#FF6B6B;letter-spacing:0.06em;">⚠ MODEL FILE NOT FOUND</div>
      <div style="font-size:0.85rem;color:#7A5050;margin-top:0.5rem;">
        Place <code style="color:#FF9B9B;">model_pro.pkl</code> in the same folder as
        <code style="color:#FF9B9B;">app.py</code>, then restart.
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ─────────────────────────────────────────────
# MAIN LAYOUT
# ─────────────────────────────────────────────
left, right = st.columns([1.05, 0.95], gap="large")

# ═══════════════  LEFT — INPUTS  ═══════════════
with left:
    st.markdown("""
    <div style="padding:2rem 2rem 0 2.5rem;">
      <div style="font-family:'Barlow Condensed',sans-serif;font-size:0.65rem;font-weight:700;
                  letter-spacing:0.18em;text-transform:uppercase;color:#00E5A0;margin-bottom:0.8rem;">
        Configure Prediction
      </div>
    </div>""", unsafe_allow_html=True)

    # ── Store & Date
    st.markdown("""<div style="margin:0 2rem 0 2.5rem;padding:1.25rem 1.4rem 0.7rem;
                background:#0A1018;border:1px solid #1A2A38;border-radius:6px;margin-bottom:0.85rem;">
      <div style="font-family:'Barlow Condensed',sans-serif;font-size:0.62rem;font-weight:700;
                  letter-spacing:0.18em;text-transform:uppercase;color:#2A4A60;margin-bottom:0.9rem;">
        Store &amp; Date
      </div>""", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        store = st.number_input("Store Number", min_value=1, max_value=45, value=1, step=1)
    with c2:
        sel_date = st.date_input("Week Date", value=date(2012,6,15),
                                  min_value=date(2010,1,1), max_value=date(2013,12,31))

    day   = sel_date.day
    month = sel_date.month
    year  = sel_date.year
    week  = int(sel_date.isocalendar()[1])

    badges = "".join(
        f'<span style="background:#0F161F;border:1px solid #1A2A38;border-radius:3px;'
        f'padding:2px 9px;font-family:JetBrains Mono,monospace;font-size:0.68rem;color:#3A6A80;">'
        f'{k} <span style="color:#C0D0E0;font-weight:500;">{v}</span></span>'
        for k,v in [("Day",day),("Month",month),("Year",year),("ISO Week",week)]
    )
    st.markdown(f'<div style="display:flex;gap:6px;flex-wrap:wrap;margin:0.5rem 0 0.15rem;">{badges}</div>',
                unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Economic indicators
    st.markdown("""<div style="margin:0 2rem 0 2.5rem;padding:1.25rem 1.4rem 0.7rem;
                background:#0A1018;border:1px solid #1A2A38;border-radius:6px;margin-bottom:0.85rem;">
      <div style="font-family:'Barlow Condensed',sans-serif;font-size:0.62rem;font-weight:700;
                  letter-spacing:0.18em;text-transform:uppercase;color:#2A4A60;margin-bottom:0.9rem;">
        Economic Indicators
      </div>""", unsafe_allow_html=True)

    e1, e2 = st.columns(2)
    with e1:
        temperature  = st.number_input("Temperature (°F)", min_value=-20.0, max_value=120.0,
                                        value=65.0, step=0.1, format="%.1f")
        cpi          = st.number_input("CPI", min_value=100.0, max_value=260.0,
                                        value=211.0, step=0.1, format="%.2f")
    with e2:
        fuel_price   = st.number_input("Fuel Price (₹/gal)", min_value=1.0, max_value=6.5,
                                        value=3.50, step=0.01, format="%.2f")
        unemployment = st.number_input("Unemployment (%)", min_value=1.0, max_value=20.0,
                                        value=7.8, step=0.1, format="%.1f")
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Holiday flag
    st.markdown("""<div style="margin:0 2rem 0 2.5rem;padding:1.1rem 1.4rem 0.9rem;
                background:#0A1018;border:1px solid #1A2A38;border-radius:6px;margin-bottom:1.1rem;">
      <div style="font-family:'Barlow Condensed',sans-serif;font-size:0.62rem;font-weight:700;
                  letter-spacing:0.18em;text-transform:uppercase;color:#2A4A60;margin-bottom:0.7rem;">
        Holiday Flag
      </div>""", unsafe_allow_html=True)

    holiday_opt  = st.radio("Holiday?", ["Regular week","Holiday week"],
                             horizontal=True, label_visibility="collapsed")
    holiday_flag = 1 if "Holiday" in holiday_opt else 0

    hint = ('🎯 <span style="color:#00E5A0;">Holiday weeks typically add ₹150k–₹300k in sales</span>'
            if holiday_flag
            else '📅 <span style="color:#2A4A60;">Standard week — no holiday uplift applied</span>')
    st.markdown(f'<div style="font-size:0.8rem;margin-top:0.3rem;">{hint}</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Predict
    st.markdown('<div style="margin:0 2rem 0 2.5rem;">', unsafe_allow_html=True)
    predict = st.button("→  PREDICT WEEKLY SALES")
    st.markdown("</div>", unsafe_allow_html=True)


# ═══════════════  RIGHT — OUTPUT  ═══════════════
with right:
    st.markdown("""
    <div style="padding:2rem 2.5rem 0 1rem;">
      <div style="font-family:'Barlow Condensed',sans-serif;font-size:0.65rem;font-weight:700;
                  letter-spacing:0.18em;text-transform:uppercase;color:#00E5A0;margin-bottom:0.8rem;">
        Prediction Output
      </div>
    </div>""", unsafe_allow_html=True)

    if predict:
        X_in = np.array([[store, holiday_flag, temperature,
                          fuel_price, cpi, unemployment,
                          day, month, year, week]], dtype=float)

        pred = float(model.predict(X_in)[0])

        if pred < 500_000:
            tier, tc, tbg = "LOW VOLUME",    "#F87060", "#1A0A08"
        elif pred < 1_200_000:
            tier, tc, tbg = "AVERAGE",       "#F5C842", "#1A1608"
        elif pred < 2_000_000:
            tier, tc, tbg = "ABOVE AVERAGE", "#00E5A0", "#041A12"
        else:
            tier, tc, tbg = "HIGH VOLUME",   "#00E5A0", "#041A12"

        # Result card
        st.markdown(f"""
        <div style="margin:0 2.5rem 0.9rem 1rem;padding:2rem 2rem 1.6rem;
                    background:{tbg};border:1px solid {tc}44;border-radius:6px;
                    position:relative;overflow:hidden;">
          <div style="position:absolute;top:0;left:0;right:0;height:3px;background:{tc};"></div>
          <div style="font-family:'Barlow Condensed',sans-serif;font-size:0.62rem;font-weight:700;
                      letter-spacing:0.16em;text-transform:uppercase;color:{tc}99;margin-bottom:0.3rem;">
            Predicted Weekly Sales
          </div>
          <div style="font-family:'Barlow Condensed',sans-serif;font-size:3.6rem;font-weight:800;
                      color:{tc};letter-spacing:0.01em;line-height:1;margin:0.2rem 0;">
            ₹{pred:,.0f}
          </div>
          <div style="margin-top:0.7rem;display:flex;align-items:center;gap:10px;">
            <span style="background:{tc}22;border:1px solid {tc}55;border-radius:3px;
                         padding:2px 10px;font-family:'Barlow Condensed',sans-serif;
                         font-size:0.7rem;font-weight:700;letter-spacing:0.1em;color:{tc};">
              {tier}
            </span>
            <span style="font-size:0.78rem;color:#3A5A70;font-family:'Barlow',sans-serif;">
              Store #{store} &nbsp;·&nbsp; {"🎯 Holiday" if holiday_flag else "📅 Regular"}
              &nbsp;·&nbsp; {sel_date.strftime("%d %b %Y")} (Wk {week})
            </span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Quick metrics
        st.markdown(f"""
        <div style="margin:0 2.5rem 0.85rem 1rem;
                    display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;">
          {"".join(
            f'<div style="background:#0A1018;border:1px solid #1A2A38;border-radius:5px;'
            f'padding:0.75rem 0.9rem;text-align:center;">'
            f'<div style="font-family:JetBrains Mono,monospace;font-size:1.0rem;'
            f'font-weight:500;color:#DDE3EC;">{v}</div>'
            f'<div style="font-family:Barlow Condensed,sans-serif;font-size:0.6rem;'
            f'letter-spacing:0.1em;text-transform:uppercase;color:#2A4A60;margin-top:2px;">{k}</div>'
            f'</div>'
            for k, v in [
                ("In Millions",  f"₹{pred/1e6:.2f}M"),
                ("Daily Avg",    f"₹{pred/7:,.0f}"),
                ("Annual ×52",   f"₹{pred*52/1e6:.1f}M"),
            ]
          )}
        </div>
        """, unsafe_allow_html=True)

        # Holiday delta
        Xb = X_in.copy(); Xb[0][1] = 0
        Xh = X_in.copy(); Xh[0][1] = 1
        delta = float(model.predict(Xh)[0]) - float(model.predict(Xb)[0])
        dc    = "#00E5A0" if delta >= 0 else "#F87060"
        sign  = "↑" if delta >= 0 else "↓"
        st.markdown(f"""
        <div style="margin:0 2.5rem 0.85rem 1rem;padding:0.65rem 1rem;
                    background:#0A1018;border-left:3px solid {dc};
                    border-radius:0 4px 4px 0;font-size:0.82rem;color:#4A6A80;">
          Holiday impact for Store #{store}: &nbsp;
          <strong style="color:{dc};">{sign} ₹{abs(delta):,.0f}</strong>
          &nbsp; vs a regular week
        </div>
        """, unsafe_allow_html=True)

        # Gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=pred,
            number={"prefix":"₹","valueformat":",.0f",
                    "font":{"family":"JetBrains Mono","size":18,"color":"#DDE3EC"}},
            gauge={
                "axis":{"range":[0,3_000_000],
                        "tickfont":{"family":"JetBrains Mono","size":9,"color":"#3A5A70"},
                        "tickformat":"₹,.0f","nticks":6},
                "bar":{"color":tc,"thickness":0.25},
                "bgcolor":"#0A1018","borderwidth":0,
                "steps":[
                    {"range":[0,500_000],"color":"#0D1520"},
                    {"range":[500_000,1_200_000],"color":"#0F1C20"},
                    {"range":[1_200_000,2_000_000],"color":"#0D1E18"},
                    {"range":[2_000_000,3_000_000],"color":"#0A1A14"},
                ],
                "threshold":{"line":{"color":"#F5C842","width":2},
                             "thickness":0.8,"value":1_200_000},
            },
        ))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
            font={"family":"Barlow","color":"#4A6A80"},
            margin={"t":20,"b":5,"l":20,"r":20},height=185,
        )
        st.markdown('<div style="margin:0 2.5rem 0 1rem;">', unsafe_allow_html=True)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False})
        st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.markdown("""
        <div style="margin:0 2.5rem 0 1rem;border:1px dashed #1A2A38;
                    border-radius:6px;padding:3.5rem 2rem;text-align:center;">
          <div style="font-family:'Barlow Condensed',sans-serif;font-size:2rem;
                      font-weight:700;color:#1A2A38;letter-spacing:0.04em;">
            SET INPUTS &amp; PREDICT
          </div>
          <div style="font-size:0.8rem;color:#1E3040;margin-top:0.5rem;font-style:italic;">
            Configure store parameters on the left, then click predict
          </div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# BOTTOM TABS
# ─────────────────────────────────────────────
st.markdown('<div style="margin:1.5rem 2.5rem 0;"><hr style="border:none;border-top:1px solid #1A2A38;margin-bottom:1.2rem;"></div>', unsafe_allow_html=True)

st.markdown('<div style="margin:0 2.5rem;">', unsafe_allow_html=True)
tab1, tab2, tab3 = st.tabs(["Feature Importance", "Sensitivity Analysis", "Model Comparison"])

# ── Tab 1
with tab1:
    names = (list(model.feature_names_in_)
             if hasattr(model, "feature_names_in_") else FEATURES)
    imp   = (model.feature_importances_
             if hasattr(model, "feature_importances_") else
             [0.42,0.01,0.04,0.02,0.18,0.12,0.02,0.03,0.07,0.09])

    order = np.argsort(imp)
    clrs  = ["#00E5A0" if i == order[-1]
             else "#1A6A50" if i in order[-3:]
             else "#1A3530" for i in range(len(names))]

    fig2 = go.Figure(go.Bar(
        y=[names[i] for i in order],
        x=[imp[i]   for i in order],
        orientation="h",
        marker_color=[clrs[i] for i in order],
        marker_line_width=0,
        text=[f"{imp[i]:.3f}" for i in order],
        textposition="outside",
        textfont={"family":"JetBrains Mono","size":10,"color":"#3A5A70"},
        hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
    ))
    fig2.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
        font={"family":"Barlow","color":"#4A6A80"},
        margin={"t":10,"b":10,"l":10,"r":55},
        xaxis={"gridcolor":"#1A2A38","showline":False,"zeroline":False,
               "tickfont":{"family":"JetBrains Mono","size":9}},
        yaxis={"gridcolor":"rgba(0,0,0,0)","showline":False,
               "tickfont":{"family":"JetBrains Mono","size":10,"color":"#8AA0B0"}},
        height=310,
    )
    st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar":False})
    st.markdown("""<div style="font-size:0.8rem;color:#2A4A60;font-style:italic;padding-bottom:0.5rem;">
    Store identity dominates — large-format stores have fundamentally higher baselines.
    CPI &amp; Unemployment capture macro purchasing power. Week number encodes seasonality.
    </div>""", unsafe_allow_html=True)

# ── Tab 2
with tab2:
    sc1, sc2 = st.columns([0.28, 0.72])
    with sc1:
        sweep = st.selectbox("Sweep variable",
                              ["Store","Temperature","Fuel_Price","CPI","Unemployment","Week"])

    ranges = {
        "Store":        np.arange(1, 46),
        "Temperature":  np.linspace(-10, 110, 60),
        "Fuel_Price":   np.linspace(2.0, 5.5, 60),
        "CPI":          np.linspace(125, 235, 60),
        "Unemployment": np.linspace(3.0, 14.0, 60),
        "Week":         np.arange(1, 53),
    }
    base = {"Store":1,"Holiday_Flag":0,"Temperature":65.0,"Fuel_Price":3.5,
            "CPI":211.0,"Unemployment":7.8,"Day":15,"Month":6,"Year":2012,"Week":24}

    preds_sw = [float(model.predict(
        np.array([[{**base, sweep:v}[f] for f in FEATURES]])
    )[0]) for v in ranges[sweep]]

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(
        x=ranges[sweep], y=preds_sw, mode="lines",
        line={"color":"#00E5A0","width":2.5},
        fill="tozeroy", fillcolor="rgba(0,229,160,0.05)",
       hovertemplate=f"<b>{sweep}: %{{x:.2f}}</b><br>Sales: ₹%{{y:,.0f}}<extra></extra>",
    ))
    fig3.add_hline(y=np.mean(preds_sw), line_dash="dot",
                   line_color="rgba(245,200,66,0.5)", line_width=1.5,
                   annotation_text=f"Avg ₹{np.mean(preds_sw):,.0f}",
                   annotation_font={"family":"JetBrains Mono","size":10,"color":"#F5C842"})
    fig3.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
    font={"family":"Barlow","color":"#4A6A80"},
    margin={"t":15,"b":20,"l":10,"r":10},
    xaxis={
        "title":{"text": sweep, "font":{"family":"Barlow Condensed","size":11}},
        "gridcolor":"#1A2A38","showline":False,"zeroline":False,
        "tickfont":{"family":"JetBrains Mono","size":9}
    },
    yaxis={
        "title":{"text":"Predicted Sales (₹)", "font":{"family":"Barlow Condensed","size":11}},
        "tickformat":"₹,.0f",
        "gridcolor":"#1A2A38","showline":False,"zeroline":False,
        "tickfont":{"family":"JetBrains Mono","size":9}
    },
    height=280,
)
    st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar":False})

# ── Tab 3
with tab3:
    fig4 = go.Figure()
    fig4.add_trace(go.Bar(
        name="Linear Regression (baseline)",
        x=["R² Score","Error (normalised)"], y=[0.1324, 1.0],
        marker_color="rgba(248,112,96,0.5)",
        marker_line_color="#F87060", marker_line_width=1,
        text=["R²=0.13","High Error"], textposition="outside",
        textfont={"family":"JetBrains Mono","size":10,"color":"#F87060"},
    ))
    fig4.add_trace(go.Bar(
        name="XGBoost (optimised)",
        x=["R² Score","Error (normalised)"], y=[0.97, 0.15],
        marker_color="rgba(0,229,160,0.5)",
        marker_line_color="#00E5A0", marker_line_width=1,
        text=["R²=0.97","~85% lower"], textposition="outside",
        textfont={"family":"JetBrains Mono","size":10,"color":"#00E5A0"},
    ))
    fig4.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
        barmode="group", bargap=0.35,
        font={"family":"Barlow","color":"#4A6A80"},
        margin={"t":20,"b":10,"l":10,"r":10},
        legend={"font":{"family":"Barlow Condensed","size":11},"bgcolor":"rgba(0,0,0,0)"},
        xaxis={"gridcolor":"rgba(0,0,0,0)","showline":False,
               "tickfont":{"family":"JetBrains Mono","size":11,"color":"#8AA0B0"}},
        yaxis={"gridcolor":"#1A2A38","showline":False,"zeroline":False,
               "tickfont":{"family":"JetBrains Mono","size":9}},
        height=280,
    )
    st.plotly_chart(fig4, use_container_width=True, config={"displayModeBar":False})

    st.markdown("""
    <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;margin-top:0.5rem;">
      <div style="background:#0A1018;border:1px solid #1A2A38;border-radius:5px;
                  padding:0.8rem 1rem;text-align:center;">
        <div style="font-family:JetBrains Mono,monospace;font-size:1.3rem;color:#F87060;">0.1324</div>
        <div style="font-family:Barlow Condensed,sans-serif;font-size:0.6rem;letter-spacing:0.1em;
                    text-transform:uppercase;color:#2A4A60;margin-top:2px;">Baseline R²</div>
      </div>
      <div style="background:#0A1018;border:1px solid #1A2A38;border-radius:5px;
                  padding:0.8rem 1rem;text-align:center;">
        <div style="font-family:JetBrains Mono,monospace;font-size:1.3rem;color:#00E5A0;">0.97+</div>
        <div style="font-family:Barlow Condensed,sans-serif;font-size:0.6rem;letter-spacing:0.1em;
                    text-transform:uppercase;color:#2A4A60;margin-top:2px;">XGBoost R²</div>
      </div>
      <div style="background:#0A1018;border:1px solid #1A2A38;border-radius:5px;
                  padding:0.8rem 1rem;text-align:center;">
        <div style="font-family:JetBrains Mono,monospace;font-size:1.3rem;color:#F5C842;">~85%</div>
        <div style="font-family:Barlow Condensed,sans-serif;font-size:0.6rem;letter-spacing:0.1em;
                    text-transform:uppercase;color:#2A4A60;margin-top:2px;">RMSE Reduction</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)

# Footer
st.markdown("""
<div style="margin:2rem 2.5rem 1rem;text-align:center;
            font-family:'Barlow Condensed',sans-serif;
            font-size:0.62rem;letter-spacing:0.12em;text-transform:uppercase;color:#1A2A38;">
  Walmart Sales Predictor &nbsp;·&nbsp; XGBoost 1000 Trees &nbsp;·&nbsp;
  Rathore &nbsp;·&nbsp; Shukla &nbsp;·&nbsp; Parashar
</div>
""", unsafe_allow_html=True)
