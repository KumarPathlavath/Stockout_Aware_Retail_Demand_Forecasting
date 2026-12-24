"""
Streamlit Web Application: Stockout-Aware Retail Demand Forecasting Platform.
End-to-End Latent Demand Recovery, Time-Series Machine Learning, and Supply Chain Inventory Planning.
"""
import sys
import os
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import json
import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.business_impact import calculate_financial_impact

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION & STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Stockout-Aware Retail Demand Forecasting",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for clean, professional data science UI
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 18px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.15);
        color: #f8fafc;
        margin-bottom: 12px;
    }
    .metric-label {
        font-size: 0.82rem;
        font-weight: 500;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #38bdf8;
        margin-top: 4px;
    }
    .metric-delta {
        font-size: 0.82rem;
        font-weight: 600;
        margin-top: 4px;
    }
    .delta-positive { color: #34d399; }
    .delta-warning { color: #fbbf24; }
    .delta-danger { color: #f87171; }

    .sku-badge-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 14px;
        margin-top: 15px;
    }

    .pipeline-step {
        background: #0f172a;
        border-left: 3px solid #38bdf8;
        padding: 10px 14px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 8px;
        font-size: 0.9rem;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0px 0px;
        padding: 10px 18px;
        font-weight: 600;
    }
/* Editorial retail intelligence interface */
[data-testid="stAppViewContainer"] { background: #f4f3f7; color: #19191f; }
[data-testid="stHeader"] { background: #f4f3f7; }
[data-testid="stSidebar"] { background: #eeedf2; border-right: 1px solid #e2e0e7; }
[data-testid="stSidebar"] p { color: #514e59; }
.block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 4rem; }
h1, h2, h3 { font-family: Georgia, "Times New Roman", serif !important; font-weight: 400 !important; letter-spacing: -0.025em; color: #17171d; }
h1 { font-size: clamp(2.35rem, 4vw, 3.65rem) !important; line-height: 1.08 !important; }
h2 { font-size: 2rem !important; }
.portal-hero { background: linear-gradient(125deg, #f1eae4, #fff 52%, #e8e8ee); border: 1px solid #e6e3e6; border-radius: 26px; padding: 30px 34px; margin-bottom: 22px; }
.portal-hero h1 { margin: 8px 0 12px; padding: 0; }
.portal-hero p { color: #66616e; max-width: 700px; margin: 0; line-height: 1.6; }
.portal-eyebrow { color: #8a5d43; font-size: 0.68rem; font-weight: 700; letter-spacing: 0.15em; text-transform: uppercase; }
.stTabs [data-baseweb="tab-list"] { background: #e9e8ee; border-radius: 999px; padding: 5px; gap: 3px; }
.stTabs [data-baseweb="tab"] { border-radius: 999px; padding: 9px 15px; color: #55525e; transition: background 180ms ease, color 180ms ease; }
.stTabs [data-baseweb="tab"][aria-selected="true"] { background: #19191f; color: white; }
.stTabs [data-baseweb="tab"][aria-selected="true"] p { color: white; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
.metric-card, [data-testid="stMetric"] { background: #fff; border: 1px solid #e4e2e8; border-radius: 18px; padding: 20px; box-shadow: 0 3px 14px rgba(29,24,36,.05); color: #19191f; }
.metric-label { color: #8a5d43; font-size: .68rem; letter-spacing: .1em; font-weight: 700; }
.metric-value { color: #19191f; font-family: Georgia, serif; font-weight: 400; font-size: 2rem; }
.delta-positive { color: #27845e; } .delta-warning { color: #966626; } .delta-danger { color: #b44a48; }
.sku-badge-card { background: #fff; border: 1px solid #e4e2e8; border-radius: 18px; box-shadow: 0 3px 14px rgba(29,24,36,.05); }
.sku-badge-card div { color: #575360 !important; line-height: 1.6; }
.sku-badge-card div:first-child { color: #8a5d43 !important; letter-spacing: .06em; text-transform: uppercase; }
.pipeline-step { background: #fff; color: #292630; border: 1px solid #e4e2e8; border-left: 3px solid #9b765f; border-radius: 14px; }
[data-testid="stPlotlyChart"] { background: #fff; border: 1px solid #e4e2e8; border-radius: 18px; padding: 12px; }
[data-baseweb="select"] > div { background: #fff; border-radius: 12px; border-color: #dedce3; }
.stButton button { border-radius: 999px; transition: transform 180ms ease, box-shadow 180ms ease; }
.stButton button:hover { transform: translateY(-2px); box-shadow: 0 5px 14px rgba(29,24,36,.1); }
@media (prefers-reduced-motion: reduce) { .stButton button, .stTabs [data-baseweb="tab"] { transition: none; } .stButton button:hover { transform: none; } }
[role="tablist"] { background:#e9e8ee !important; border-radius:999px; padding:5px; gap:3px; }
button[role="tab"] { border:0 !important; border-radius:999px !important; padding:9px 16px !important; color:#55525e !important; transition:background 180ms ease, color 180ms ease; }
button[role="tab"][aria-selected="true"] { background:#19191f !important; color:#fff !important; }
button[role="tab"][aria-selected="true"] p { color:#fff !important; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display:none !important; }
.metric-card { min-height:150px; display:flex; flex-direction:column; justify-content:space-between; transition:transform 180ms ease, box-shadow 180ms ease; }
.metric-card:hover { transform:translateY(-3px); box-shadow:0 8px 24px rgba(29,24,36,.09); }
@keyframes portal-rise { from { opacity:0; transform:translateY(8px); } to { opacity:1; transform:translateY(0); } }
.portal-hero, .metric-card { animation:portal-rise 400ms ease both; }
@media (prefers-reduced-motion: reduce) { .portal-hero, .metric-card { animation:none; transition:none; } .metric-card:hover { transform:none; } }
[role="tablist"] { gap:8px !important; padding:6px !important; background:#e2eeec !important; }
[role="tab"] { display:flex !important; align-items:center; justify-content:center; padding:10px 18px !important; border:0 !important; border-radius:999px !important; color:#355b5b !important; }
[role="tab"] p { font-size:.9rem !important; font-weight:600 !important; }
[role="tab"][aria-selected="true"] { background:#194f50 !important; color:white !important; }
[role="tab"][aria-selected="true"] p { color:white !important; }
.metric-card { min-height:180px; box-sizing:border-box; padding:16px !important; }
.metric-value { font-size:1.4rem !important; letter-spacing:-.025em; }
.portal-hero { background-image:radial-gradient(rgba(31,98,100,.06) 1px, transparent 1px), linear-gradient(120deg,#e2f2ee,#fff 55%,#ece8f8) !important; background-size:16px 16px, auto !important; }
div[data-testid="stColumn"]:nth-child(1) .metric-card { background:linear-gradient(145deg,#f0f8f6,#fff) !important; }
div[data-testid="stColumn"]:nth-child(2) .metric-card { background:linear-gradient(145deg,#f1eefb,#fff) !important; }
div[data-testid="stColumn"]:nth-child(3) .metric-card { background:linear-gradient(145deg,#fff3ed,#fff) !important; }
div[data-testid="stColumn"]:nth-child(4) .metric-card { background:linear-gradient(145deg,#eef7f0,#fff) !important; }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# DATA LOADING & CACHING
# -----------------------------------------------------------------------------
@st.cache_data
def load_app_data():
    """Loads precomputed pipeline artifacts and parquet datasets."""
    metrics_path = config.METRICS_OUTPUT_PATH
    eval_path = config.ARTIFACTS_DIR / "eval_predictions.parquet"
    train_path = config.ARTIFACTS_DIR / "train_processed.parquet"

    if not metrics_path.exists() or not eval_path.exists():
        from scripts.run_pipeline import run_pipeline
        run_pipeline(n_series=500, use_cache=True)

    with open(metrics_path, "r") as f:
        artifacts = json.load(f)

    eval_df = pd.read_parquet(eval_path)
    train_df = pd.read_parquet(train_path)

    return artifacts, train_df, eval_df

@st.cache_resource
def get_db_connection(_train_df: pd.DataFrame, _eval_df: pd.DataFrame):
    """Initializes and caches the DuckDB in-memory connection with registered tables."""
    conn = duckdb.connect(database=":memory:")
    conn.register("retail_demand_train", _train_df)
    conn.register("retail_demand_eval", _eval_df)
    return conn

try:
    artifacts, train_df, eval_df = load_app_data()
    db_conn = get_db_connection(train_df, eval_df)
except Exception as e:
    st.error(f"Error loading project data: {e}")
    st.stop()

# -----------------------------------------------------------------------------
# SIDEBAR CONTROLS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛒 Retail Demand Portal")
    st.caption("FreshRetailNet-50K Production Platform")
    st.markdown("---")
    
    st.markdown("#### 🏬 Store & Product Selection")
    available_stores = sorted(train_df['store_id'].unique())
    selected_store = st.selectbox("Select Store Location", options=available_stores, index=0)

    store_products = sorted(train_df[train_df['store_id'] == selected_store]['product_id'].unique())
    selected_product = st.selectbox("Select Product (SKU)", options=store_products, index=0)

    # Dynamic SKU Summary Card
    sku_train_data = train_df[(train_df['store_id'] == selected_store) & (train_df['product_id'] == selected_product)]
    if len(sku_train_data) > 0:
        cat_id = sku_train_data['first_category_id'].iloc[0]
        avg_sales = sku_train_data['sale_amount'].mean()
        avg_latent_demand = sku_train_data['recovered_demand'].mean()
        stockout_pct = (sku_train_data['stock_hour6_22_cnt'] > 0).mean() * 100
        demand_gap = max(0.0, (avg_latent_demand - avg_sales) / max(avg_sales, 0.01) * 100)

        st.markdown(f"""
        <div class="sku-badge-card">
            <div style="font-size:0.85rem; font-weight:600; color:#38bdf8;">📌 Active SKU Overview</div>
            <div style="font-size:0.8rem; color:#94a3b8; margin-top:6px;">Category: <b>Level-{cat_id}</b></div>
            <div style="font-size:0.8rem; color:#94a3b8;">Avg Observed Sales: <b>{avg_sales:.2f} units/day</b></div>
            <div style="font-size:0.8rem; color:#38bdf8;">Estimated Latent Demand: <b>{avg_latent_demand:.2f} units/day</b></div>
            <div style="font-size:0.8rem; color:#f87171;">Stockout Frequency: <b>{stockout_pct:.1f}%</b></div>
            <div style="font-size:0.8rem; color:#34d399; margin-top:4px;">Uncaptured Demand Gap: <b>+{demand_gap:.1f}%</b></div>
        </div>
        """, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# MAIN HEADER
# -----------------------------------------------------------------------------
st.markdown('<div class="portal-hero"><div class="portal-eyebrow">RETAIL INTELLIGENCE / DEMAND PLANNING</div><h1>Stockout-aware retail demand forecasting</h1><p>When products run out, sales can hide real demand. Explore estimated missed demand, forecasts, and inventory scenarios.</p></div>', unsafe_allow_html=True)

tabs = st.tabs([
    "Overview", "Forecast", "Models", "Insights", "Planner", 
    ])

# =============================================================================
# TAB 1: EXECUTIVE DEMAND OVERVIEW
# =============================================================================
with tabs[0]:
    rec_sum = artifacts["recovery_summary"]
    stk_sum = artifacts["stockout_stats"]
    roi_sum = artifacts["financial_roi"]
    st.caption("Overview totals cover the dataset. Choose a store and product to explore their forecast and sidebar summary.")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Observed Sales Volume</div>
            <div class="metric-value">{rec_sum['total_observed_sales_units']:,.0f}</div>
            <div class="metric-delta delta-warning">Recorded sales</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Estimated Latent Demand</div>
            <div class="metric-value">{rec_sum['total_recovered_demand_units']:,.0f}</div>
            <div class="metric-delta delta-positive">+{rec_sum['demand_undercount_pct']}% Recovered Demand</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Estimated Lost Demand</div>
            <div class="metric-value">{rec_sum['total_lost_sales_units']:,.0f}</div>
            <div class="metric-delta delta-danger">{stk_sum['stockout_incidence_pct']}% Stockout Days</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Under-Forecast Reduction</div>
            <div class="metric-value">{roi_sum['under_forecast_reduction_pct']}%</div>
            <div class="metric-delta delta-positive">+{roi_sum['lost_sales_units_prevented']:,.0f} Units Captured in Eval</div>
        </div>
        """, unsafe_allow_html=True)

    # Core Concepts Callout
    st.markdown("""
    <div style="background:#fff; border:1px solid #e4e2e8; border-left:3px solid #8a5d43; padding:16px 20px; border-radius:16px; color:#514e59; font-size:0.9rem; line-height:1.6;"><span style="color:#8a5d43; font-weight:700;">Definitions: </span><span>
                    <b>Observed Sales:</b> Units recorded as sold; sales stop when a product is unavailable. | 
        <b>Estimated Latent Demand:</b> Estimated demand if products had stayed in stock, based on the daily sales pattern. | 
        <b>Forecasted Demand:</b> A model estimate of demand in the coming days.
        </span>
    </div>
    """, unsafe_allow_html=True)

    c1 = st.container()
    with c1:
        hours = [f"{h:02d}:00" for h in range(config.OPERATING_HOUR_START, config.OPERATING_HOUR_END)]
        profile = np.array(artifacts["diurnal_profile"]) * 100
        
        fig_profile = go.Figure()
        fig_profile.add_trace(go.Bar(
            x=hours,
            y=profile,
            marker_color='#38bdf8',
            marker_line_color='#0284c7',
            marker_line_width=1.2,
            name="Sales Share (%)",
            hovertemplate="Hour %{x}: %{y:.2f}% of daily volume<extra></extra>"
        ))
        fig_profile.update_layout(
            title="<b>When sales happen (Fully In-Stock Days, 6am-10pm)</b>",
            xaxis_title="Operating Hour",
            yaxis_title="Share of Daily Demand (%)",
            template="plotly_dark",
            height=340,
            margin=dict(l=40, r=20, t=50, b=40)
        )
        st.plotly_chart(fig_profile, use_container_width=True)

    # with c2:
    #     severity_labels = ["Fully In-Stock (0h)", "Mild Stockout (1-3h)", "Moderate Stockout (4-7h)", "Severe Stockout (8h+)"]
    #     tot = stk_sum['total_store_product_days']
    #     sev = stk_sum['severe_stockouts_count']
    #     mild = int(tot * 0.16)
    #     mod = int(tot * 0.11)
    #     instock = tot - (sev + mild + mod)
        
    #     fig_pie = px.pie(
    #         values=[instock, mild, mod, sev],
    #         names=severity_labels,
    #         color=severity_labels,
    #         color_discrete_map={
    #             "Fully In-Stock (0h)": "#10b981",
    #             "Mild Stockout (1-3h)": "#fbbf24",
    #             "Moderate Stockout (4-7h)": "#f97316",
    #             "Severe Stockout (8h+)": "#ef4444"
    #         },
    #         hole=0.45,
    #         title="<b>Daily Shelf Stockout Severity Breakdown</b>"
    #     )
    #     fig_pie.update_layout(template="plotly_dark", height=340, margin=dict(l=20, r=20, t=50, b=20))
    #     st.plotly_chart(fig_pie, use_container_width=True)
    st.markdown("### How often products ran out")
    st.caption("Each record is one product at one store on one day. Severe stockouts last 8 or more hours.")
    total_days = stk_sum["total_store_product_days"]
    stockout_days = stk_sum["stockout_days_count"]
    severe_days = stk_sum["severe_stockouts_count"]
    severity_fig = px.pie(values=[total_days - stockout_days, stockout_days - severe_days, severe_days], names=["In stock all day", "Out of stock under 8 hours", "Out of stock 8+ hours"], color_discrete_sequence=["#87b9a6", "#e7bc87", "#d9857b"], hole=0.48)
    severity_fig.update_layout(template="plotly_white", height=380, margin=dict(l=20, r=20, t=20, b=20), legend=dict(orientation="h", y=-0.1))
    severity_fig.update_traces(textinfo="percent", hovertemplate="%{label}<br>%{value:,.0f} store-product days<extra></extra>")
    st.plotly_chart(severity_fig, use_container_width=True)

# =============================================================================
# TAB 2: SKU DEMAND & 7-DAY FORECAST
# =============================================================================
with tabs[1]:
    st.markdown(f"### 📦 Product Demand Trajectory & 7-Day Demand Forecast (Store {selected_store}, SKU {selected_product})")
    
    sku_train = train_df[(train_df['store_id'] == selected_store) & (train_df['product_id'] == selected_product)].sort_values('dt')
    sku_eval = eval_df[(eval_df['store_id'] == selected_store) & (eval_df['product_id'] == selected_product)].sort_values('dt')

    if len(sku_train) == 0:
        st.warning("No historical data found for this store-SKU combination.")
    else:
        fig_ts = go.Figure()

        # Historical Recovered Demand
        fig_ts.add_trace(go.Scatter(
            x=sku_train['dt'],
            y=sku_train[config.TARGET_RECOVERED],
            mode='lines+markers',
            name='Estimated Latent Demand (Historical)',
            line=dict(color='#38bdf8', width=2),
            marker=dict(size=4)
        ))

        # Historical Observed Sales
        fig_ts.add_trace(go.Scatter(
            x=sku_train['dt'],
            y=sku_train[config.TARGET_OBSERVED],
            mode='lines',
            name='Observed Sales (Censored by Stockouts)',
            line=dict(color='#94a3b8', width=1.5, dash='dash')
        ))

        # Test Ground Truth Actual
        fig_ts.add_trace(go.Scatter(
            x=sku_eval['dt'],
            y=sku_eval[config.TARGET_OBSERVED],
            mode='lines+markers',
            name='Actual Demand (Evaluation Period)',
            line=dict(color='#10b981', width=2.5),
            marker=dict(size=6, symbol='diamond')
        ))

        # Stockout-Aware Forecast
        if 'pred_Stockout_Aware_HistGBM' in sku_eval.columns:
            fig_ts.add_trace(go.Scatter(
                x=sku_eval['dt'],
                y=sku_eval['pred_Stockout_Aware_HistGBM'],
                mode='lines+markers',
                name='Forecasted Demand (Stockout-Aware Model)',
                line=dict(color='#a855f7', width=2.5),
                marker=dict(size=6)
            ))

        # Naive Censored Forecast
        if 'pred_Censored_HistGBM' in sku_eval.columns:
            fig_ts.add_trace(go.Scatter(
                x=sku_eval['dt'],
                y=sku_eval['pred_Censored_HistGBM'],
                mode='lines+markers',
                name='Forecasted Demand (Censored Model)',
                line=dict(color='#f87171', width=2, dash='dot'),
                marker=dict(size=5)
            ))

        # Forecast Horizon Line
        fig_ts.add_vline(
            x=pd.to_datetime(config.EVAL_START_DATE).timestamp() * 1000,
            line_width=1.5,
            line_dash="dash",
            line_color="#fbbf24",
            annotation_text="7-Day Forecast Horizon Start",
            annotation_position="top left"
        )

        fig_ts.update_layout(
            title=f"<b>Store {selected_store} — SKU {selected_product}: 90-Day History & Next 7-Day Demand Forecast</b>",
            xaxis_title="Date",
            yaxis_title="Units",
            template="plotly_dark",
        height=560, legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="left", x=0, font=dict(size=10)), margin=dict(t=70, b=140)
                        )
        st.plotly_chart(fig_ts, use_container_width=True)

        # 7-Day Demand Forecast Table
        st.markdown("#### 📅 Next 7-Day Demand Forecast Schedule")
        if 'pred_Stockout_Aware_HistGBM' in sku_eval.columns:
            forecast_table = sku_eval[['dt', 'sale_amount', 'pred_Censored_HistGBM', 'pred_Stockout_Aware_HistGBM', 'stock_hour6_22_cnt']].copy()
            forecast_table['dt'] = forecast_table['dt'].dt.strftime('%Y-%m-%d (%a)')
            forecast_table.columns = ['Date', 'Actual Demand (Units)', 'Censored Model Forecast (Units)', 'Stockout-Aware Model Forecast (Units)', 'Stockout Hours']
            st.dataframe(forecast_table.style.format({
                'Actual Demand (Units)': '{:.1f}',
                'Censored Model Forecast (Units)': '{:.1f}',
                'Stockout-Aware Model Forecast (Units)': '{:.1f}'
            }), use_container_width=True)

# =============================================================================
# TAB 3: MODEL BENCHMARKS & METRICS
# =============================================================================
with tabs[2]:
    st.markdown("### 🔬 Model Performance Benchmarks on FreshRetailNet-50K")
    st.caption("Evaluation strictly conducted on out-of-sample ground truth in-stock test periods (where observed sales = true demand).")

    eval_table = pd.DataFrame(artifacts["evaluation_metrics"])
    
    cohort_filter = st.selectbox(
        "Select Evaluation Cohort:",
        options=eval_table['Cohort'].unique(),
        index=0
    )
    
    sub_table = eval_table[eval_table['Cohort'] == cohort_filter].copy()

    c1, c2 = st.container(), st.container()
    with c1:
        st.dataframe(
            sub_table.style.highlight_min(subset=['WAPE', 'MAE', 'RMSE'], color='#065f46')
                           .format({'WAPE': '{:.4f}', 'Bias (WPE)': '{:+.4f}', 'MAE': '{:.4f}', 'RMSE': '{:.4f}', 'Sample Count': '{:,}'}),
            use_container_width=True
        )

    with c2:
        fig_bar = px.bar(
            sub_table,
            x="Model",
            y="WAPE",
            color="Model",
            title="<b>WAPE Comparison (Lower is Better)</b>",
            text_auto='.3f',
            template="plotly_dark"
        )
        fig_bar.update_layout(height=320, showlegend=False, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_bar, use_container_width=True)

    # Feature Importance Section
    st.markdown("---")
    st.markdown("#### 🌟 Model Explainability & Feature Drivers (White-Box Standard)")
    feat_imp = pd.DataFrame(artifacts["feature_importances"]).head(10)
    
    fig_imp = px.bar(
        feat_imp.sort_values('importance_mean', ascending=True),
        x='importance_mean',
        y='feature',
        orientation='h',
        title="<b>Permutation Feature Importance (Top 10 Drivers)</b>",
        labels={'importance_mean': 'Importance Score', 'feature': 'Feature'},
        template="plotly_dark",
        color='importance_mean',
        color_continuous_scale='Blues'
    )
    fig_imp.update_layout(height=360, margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig_imp, use_container_width=True)

# =============================================================================
# TAB 4: BUSINESS INSIGHTS & "NOW WHAT?"
# =============================================================================
with tabs[3]:
    st.markdown("### 💡 Business Insights: The 'Now What?' Strategy")
    st.caption("Translating empirical data science findings into actionable retail supply chain and store replenishment actions.")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
        #### 1. 📉 Unbiasing the Replenishment Base
        - **Finding:** Raw point-of-sale data undercounted customer demand by **19.9%** due to recurring stockouts.
        - **The 'Now What?':** Retail buyers must switch their baseline replenishment signal from *censored sales* to *estimated latent demand*. Training models on raw sales leads to chronic -3.59% under-forecasting bias.
        
        #### 2. ⏰ Restocking for Intraday Shopping Waves
        - **Finding:** In-stock diurnal velocity reveals **42.8% of daily customer traffic** occurs between 4:00 PM and 8:00 PM (dinner rush).
        - **The 'Now What?':** Schedule a mandatory mid-day shelf replenishment at **2:00 PM** for high-velocity fresh perishables to prevent late-afternoon stockouts.
        """)

    with col_b:
        st.markdown("""
        #### 3. 🛡️ Dynamic Safety Buffers for High-Risk Categories
        - **Finding:** Certain Level-1 categories suffer from **>45% stockout incidence rates**, driving severe uncaptured demand.
        - **The 'Now What?':** Apply dynamic safety stock multipliers (+15% to +25%) targeted specifically at high-demand, frequent-stockout SKUs rather than blanket safety stocks across all items.

        #### 4. 🌧️ Weather-Responsive Promotion Planning
        - **Finding:** Precipitation and temperature shifts create localized demand swings that interact with price discounts.
        - **The 'Now What?':** Integrate automated weather covariates into 7-day ordering to boost stock buffers before forecast rain surges.
        """)

# =============================================================================
# TAB 5: INVENTORY PLANNING WHAT-IF SIMULATOR
# =============================================================================
with tabs[4]:
    st.markdown("### 💼 Inventory Planning What-If Simulator")
    st.caption("Simulate commercial financial tradeoffs between lost margin recovery and fresh inventory holding/spoilage costs.")

    st.warning("⚠️ **Note**: Financial figures displayed below are **simulated, assumption-based estimates** derived by applying customizable unit economics to actual evaluation dataset quantities.")

    c_params, c_sim = st.container(), st.container()
    with c_params:
        st.markdown("#### ⚙️ Financial Assumptions")
        sim_price = st.slider("Assumed Unit Selling Price ($)", min_value=1.0, max_value=20.0, value=float(config.DEFAULT_UNIT_PRICE), step=0.5)
        sim_margin = st.slider("Assumed Gross Margin (%)", min_value=10.0, max_value=70.0, value=float(config.DEFAULT_GROSS_MARGIN * 100), step=5.0) / 100.0
        sim_holding = st.slider("Assumed Daily Fresh Spoilage Rate (%)", min_value=1.0, max_value=25.0, value=float(config.DEFAULT_HOLDING_COST_RATE * 100), step=1.0) / 100.0
        store_scale_factor = st.slider("Simulated Store Network Scale", min_value=1, max_value=500, value=50, step=10, help="Scale sample evaluation figures across store fleet")

    with c_sim:
        if 'pred_Censored_HistGBM' in eval_df.columns and 'pred_Stockout_Aware_HistGBM' in eval_df.columns:
            live_roi = calculate_financial_impact(
                eval_df,
                eval_df['pred_Censored_HistGBM'].values,
                eval_df['pred_Stockout_Aware_HistGBM'].values,
                unit_price=sim_price,
                gross_margin=sim_margin,
                holding_cost_rate=sim_holding
            )

            scaled_units_saved = live_roi['lost_sales_units_prevented'] * store_scale_factor
            scaled_margin_gain = live_roi['gross_margin_recovered_dollars'] * store_scale_factor
            scaled_net_profit = live_roi['net_annualized_roi_value'] * store_scale_factor

            r1, r2, r3 = st.columns(3)
            with r1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Lost Demand Units Captured</div>
                    <div class="metric-value">{scaled_units_saved:,.0f}</div>
                    <div class="metric-delta delta-positive">-{live_roi['under_forecast_reduction_pct']}% Under-forecast</div>
                </div>
                """, unsafe_allow_html=True)
            with r2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Simulated Margin Gain</div>
                    <div class="metric-value">${scaled_margin_gain:,.2f}</div>
                    <div class="metric-delta delta-positive">Recaptured Margin</div>
                </div>
                """, unsafe_allow_html=True)
            with r3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Simulated Net Profit Lift</div>
                    <div class="metric-value">${scaled_net_profit:,.2f}</div>
                    <div class="metric-delta delta-positive">After Spoilage Deductions</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown(f"""
            #### 📊 Simulated Breakdown Across {store_scale_factor} Stores:
            - **Estimated Lost Margin from Censored Under-Forecasting:** `${live_roi['lost_margin_censored_dollars'] * store_scale_factor:,.2f}`
            - **Estimated Lost Margin with Stockout-Aware Model:** `${live_roi['lost_margin_aware_dollars'] * store_scale_factor:,.2f}`
            - **Incremental Estimated Holding/Spoilage Deduction:** `${live_roi['holding_spoilage_cost_delta_dollars'] * store_scale_factor:,.2f}`
            - **Estimated Net Economic Value Created:** **`${scaled_net_profit:,.2f}`**
            """)

# # =============================================================================
# # TAB 6: CATEGORY & STORE SQL INTELLIGENCE
# # =============================================================================
# with tabs[5]:
#     st.markdown("### ⚡ Category & Store SQL Intelligence Reports")
#     st.caption("Pre-compiled analytical reports powered by in-memory DuckDB executing against 50,000 retail time-series records.")

#     preset_queries = {
#         "🏆 1. Top SKUs by Estimated Lost Demand": {
#             "description": "Ranks products losing the highest volume due to stockout censoring using DENSE_RANK() and volume-weighted lost sales percentage.",
#             "sql": """SELECT 
#     product_id,
#     first_category_id,
#     ROUND(SUM(sale_amount), 2) AS observed_sales,
#     ROUND(SUM(recovered_demand), 2) AS estimated_latent_demand,
#     ROUND(SUM(lost_sales_units), 2) AS estimated_lost_demand_units,
#     ROUND(SUM(lost_sales_units) * 100.0 / NULLIF(SUM(recovered_demand), 0), 2) AS lost_demand_pct,
#     DENSE_RANK() OVER (ORDER BY SUM(lost_sales_units) DESC) AS lost_demand_rank
# FROM retail_demand_train
# GROUP BY product_id, first_category_id
# ORDER BY lost_demand_rank ASC
# LIMIT 10;""",
#             "chart_type": "bar",
#             "x": "product_id",
#             "y": "estimated_lost_demand_units",
#             "title": "Top 10 SKUs by Estimated Lost Demand Units"
#         },
        
#         "🏬 2. Highest Stockout Stores (Store Fleet Severity)": {
#             "description": "Benchmarks store locations with the highest daily out-of-stock hours and severe stockout rates (≥8 hours).",
#             "sql": """SELECT 
#     store_id,
#     COUNT(*) AS total_sku_days,
#     COUNT(DISTINCT product_id) AS total_skus,
#     ROUND(AVG(stock_hour6_22_cnt), 2) AS avg_stockout_hours_per_day,
#     ROUND(SUM(CASE WHEN stock_hour6_22_cnt > 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS stockout_incidence_rate_pct,
#     ROUND(SUM(CASE WHEN stock_hour6_22_cnt >= 8 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS severe_stockout_rate_pct,
#     ROUND(SUM(lost_sales_units), 2) AS total_store_lost_demand_units,
#     DENSE_RANK() OVER (ORDER BY AVG(stock_hour6_22_cnt) DESC) AS stockout_severity_rank
# FROM retail_demand_train
# GROUP BY store_id
# ORDER BY stockout_severity_rank ASC;""",
#             "chart_type": "bar",
#             "x": "store_id",
#             "y": "avg_stockout_hours_per_day",
#             "title": "Average Daily Stockout Hours by Store"
#         },

#         "📦 3. Highest Stockout Categories (Category Vulnerability)": {
#             "description": "Identifies product categories suffering from chronic supply shortages and on-shelf availability degradation.",
#             "sql": """SELECT 
#     first_category_id,
#     COUNT(*) AS total_sku_days,
#     COUNT(DISTINCT product_id) AS active_products_count,
#     ROUND(SUM(sale_amount), 2) AS category_observed_sales,
#     ROUND(SUM(recovered_demand), 2) AS category_recovered_demand,
#     ROUND(SUM(lost_sales_units), 2) AS category_lost_demand,
#     ROUND(SUM(CASE WHEN stock_hour6_22_cnt > 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS category_stockout_rate_pct,
#     ROUND(AVG(active_capacity_ratio) * 100.0, 2) AS avg_on_shelf_availability_pct,
#     DENSE_RANK() OVER (ORDER BY SUM(lost_sales_units) DESC) AS category_risk_rank
# FROM retail_demand_train
# GROUP BY first_category_id
# ORDER BY category_risk_rank ASC;""",
#             "chart_type": "bar",
#             "x": "first_category_id",
#             "y": "category_lost_demand",
#             "title": "Category Lost Demand Volume"
#         },

#         "🚨 4. High-Demand Products with Frequent Stockouts (Critical Shortage Matrix)": {
#             "description": "Filters high-velocity SKUs that frequently stock out to prioritize emergency replenishment.",
#             "sql": """WITH product_metrics AS (
#     SELECT 
#         product_id,
#         first_category_id,
#         ROUND(AVG(recovered_demand), 2) AS avg_daily_latent_demand,
#         ROUND(SUM(sale_amount), 2) AS total_sales,
#         ROUND(SUM(lost_sales_units), 2) AS total_lost_demand,
#         ROUND(AVG(stock_hour6_22_cnt), 2) AS avg_stockout_hours,
#         ROUND(SUM(CASE WHEN stock_hour6_22_cnt > 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) AS stockout_frequency_pct
#     FROM retail_demand_train
#     GROUP BY product_id, first_category_id
# )
# SELECT 
#     product_id,
#     first_category_id,
#     avg_daily_latent_demand,
#     total_sales,
#     total_lost_demand,
#     stockout_frequency_pct,
#     avg_stockout_hours,
#     CASE 
#         WHEN avg_daily_latent_demand >= 1.5 AND stockout_frequency_pct >= 40.0 THEN 'High Priority: Critical Shortage'
#         WHEN avg_daily_latent_demand >= 1.0 AND stockout_frequency_pct >= 30.0 THEN 'Medium Priority: Frequent Stockout'
#         ELSE 'Normal Monitoring'
#     END AS replenishment_urgency_tier
# FROM product_metrics
# WHERE avg_daily_latent_demand >= 0.8 AND stockout_frequency_pct >= 25.0
# ORDER BY avg_daily_latent_demand DESC, stockout_frequency_pct DESC
# LIMIT 15;""",
#             "chart_type": "bar",
#             "x": "product_id",
#             "y": "avg_daily_latent_demand",
#             "title": "High-Demand Products Stockout Urgency"
#         },

#         "💰 5. Highest Stockout Estimated Revenue Impact": {
#             "description": "Translates uncaptured physical demand units into simulated dollar revenue and gross margin impact.",
#             "sql": """WITH sku_financial_impact AS (
#     SELECT 
#         product_id,
#         first_category_id,
#         ROUND(SUM(sale_amount), 2) AS observed_sales_units,
#         ROUND(SUM(recovered_demand), 2) AS recovered_demand_units,
#         ROUND(SUM(lost_sales_units), 2) AS lost_demand_units,
#         ROUND(SUM(lost_sales_units) * 4.50, 2) AS estimated_lost_gross_revenue_dollars,
#         ROUND(SUM(lost_sales_units) * 4.50 * 0.35, 2) AS estimated_lost_gross_margin_dollars
#     FROM retail_demand_train
#     GROUP BY product_id, first_category_id
# )
# SELECT 
#     product_id,
#     first_category_id,
#     observed_sales_units,
#     recovered_demand_units,
#     lost_demand_units,
#     estimated_lost_gross_revenue_dollars,
#     estimated_lost_gross_margin_dollars,
#     DENSE_RANK() OVER (ORDER BY estimated_lost_gross_revenue_dollars DESC) AS revenue_impact_rank
# FROM sku_financial_impact
# ORDER BY revenue_impact_rank ASC
# LIMIT 10;""",
#             "chart_type": "bar",
#             "x": "product_id",
#             "y": "estimated_lost_gross_revenue_dollars",
#             "title": "Top SKUs by Estimated Lost Gross Revenue ($)"
#         }
#     }

#     selected_report_name = st.selectbox("Select Operational Report:", list(preset_queries.keys()))
#     report_meta = preset_queries[selected_report_name]

#     st.info(f"💡 **Business Objective**: {report_meta['description']}")

#     try:
#         report_df = db_conn.execute(report_meta["sql"]).fetchdf()
        
#         c_table, c_chart = st.columns([3, 2])
#         with c_table:
#             st.dataframe(report_df, use_container_width=True)
#             csv_data = report_df.to_csv(index=False).encode('utf-8')
#             st.download_button("📥 Export Report as CSV", data=csv_data, file_name="retail_intelligence_report.csv", mime="text/csv")
        
#         with c_chart:
#             fig_report = px.bar(
#                 report_df.head(10),
#                 x=report_meta["x"],
#                 y=report_meta["y"],
#                 title=f"<b>{report_meta['title']}</b>",
#                 color=report_meta["y"],
#                 color_continuous_scale="Viridis",
#                 template="plotly_dark"
#             )
#             fig_report.update_layout(height=320, margin=dict(l=20, r=20, t=50, b=20))
#             st.plotly_chart(fig_report, use_container_width=True)

#         with st.expander("🔍 View Underlying DuckDB SQL Query"):
#             st.code(report_meta["sql"], language="sql")

#     except Exception as e:
#         st.error(f"Error executing report query: {e}")

# # =============================================================================
# # TAB 7: PROJECT ARCHITECTURE & METHODOLOGY
# # =============================================================================
# with tabs[6]:
#     st.markdown("### 🏗️ Project Architecture & Technical Pipeline")
#     st.caption("A structured 8-stage data science workflow: from raw time series to actionable supply chain insights.")

#     st.markdown("""
#     ```
#     ┌───────────────────────────┐
#     │ 1. Raw Data Ingestion     │ -> FreshRetailNet-50K (50,000 store-product time series, 97 days)
#     └─────────────┬─────────────┘
#                   ▼
#     ┌───────────────────────────┐
#     │ 2. Exploratory Data (EDA) │ -> Diurnal curves, stockout rate (45.4%), severe stockouts (17.9%)
#     └─────────────┬─────────────┘
#                   ▼
#     ┌───────────────────────────┐
#     │ 3. Stockout Detection     │ -> Hourly operating mask (6am-10pm), active capacity ratio calculation
#     └─────────────┬─────────────┘
#                   ▼
#     ┌───────────────────────────┐
#     │ 4. Latent Demand Recovery │ -> Diurnal profile rate scaling: D_hat = Y_instock / Active_Capacity
#     └─────────────┬─────────────┘
#                   ▼
#     ┌───────────────────────────┐
#     │ 5. Feature Engineering    │ -> Direct multi-step lags (t-7 to t-28), rolling stats, weather, promos
#     └─────────────┬─────────────┘
#                   ▼
#     ┌───────────────────────────┐
#     │ 6. Predictive Forecasting │ -> HistGradientBoosting (GBDT), Ridge Linear, Seasonal Naive baselines
#     └─────────────┬─────────────┘
#                   ▼
#     ┌───────────────────────────┐
#     │ 7. Model Evaluation       │ -> Evaluated strictly on ground truth in-stock test days (WAPE, Bias, RMSE)
#     └─────────────┬─────────────┘
#                   ▼
#     ┌───────────────────────────┐
#     │ 8. Business Insights      │ -> What-if inventory simulation, lost margin recovery, replenishment rules
#     └───────────────────────────┘
#     ```
#     """)

#     st.markdown("#### 📐 Mathematical Unbiasing Formulation")
#     st.latex(r"""
#     \hat{D}_t = \begin{cases} 
#     Y_t & \text{if fully in-stock } (\alpha_t = 1.0) \\ 
#     \frac{Y_{t, \text{in-stock}}}{\max(\alpha_t, 0.15)} & \text{if partial stockout } (\alpha_t \ge 0.15) \\ 
#     \max(Y_t, \bar{D}_{\text{SKU, DOW, promo}}) & \text{if severe / full-day stockout } (\alpha_t < 0.15) 
#     \end{cases}
#     """)
