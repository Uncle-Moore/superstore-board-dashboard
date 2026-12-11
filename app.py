import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------
# 1. PAGE CONFIG & STYLING
# ---------------------------------------------------------
st.set_page_config(
    page_title="Executive Margin & Discount Simulator",
    page_icon="📊",
    layout="wide"
)
plt.style.use('seaborn-v0_8-whitegrid')

# ---------------------------------------------------------
# 2. PURE NUMPY RIDGE REGRESSION MODEL (NO SCIPY REQUIRED)
# ---------------------------------------------------------
class NumpyRidge:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, X_df, y_series):
        X_mat = np.asarray(X_df, dtype=float)
        y_vec = np.asarray(y_series, dtype=float)
        X_b = np.column_stack([np.ones(X_mat.shape[0]), X_mat])
        reg_matrix = self.alpha * np.eye(X_b.shape[1])
        reg_matrix[0, 0] = 0.0
        weights = np.linalg.solve(X_b.T @ X_b + reg_matrix, X_b.T @ y_vec)
        self.intercept_ = weights[0]
        self.coef_ = weights[1:]
        return self

    def predict(self, X_df):
        X_mat = np.asarray(X_df, dtype=float)
        return X_mat @ self.coef_ + self.intercept_

def build_features(data):
    cats = ['Sub-Category', 'Region', 'Segment', 'Ship Mode']
    X = pd.get_dummies(data[['Sales', 'Quantity', 'Discount'] + cats], drop_first=False, dtype=float)
    X['Sales_x_Discount'] = X['Sales'] * X['Discount']
    sub_cols = [c for c in X.columns if c.startswith('Sub-Category_')]
    for col in sub_cols:
        X[f'Sales_x_{col}'] = X['Sales'] * X[col]
    return X

# ---------------------------------------------------------
# 3. CACHED DATA LOADING & MODEL TRAINING
# ---------------------------------------------------------
@st.cache_data
def load_and_train():
    df = pd.read_csv('SampleSuperstore.csv', encoding='latin1')
    X = build_features(df)
    y = df['Profit']

    rng = np.random.default_rng(42)
    indices = rng.permutation(len(X))
    split_idx = int(len(X) * 0.8)
    train_idx, test_idx = indices[:split_idx], indices[split_idx:]

    model = NumpyRidge(alpha=1.0).fit(X.iloc[train_idx], y.iloc[train_idx])
    y_pred = model.predict(X.iloc[test_idx])
    y_test = y.iloc[test_idx]

    r2 = 1 - (np.sum((y_test - y_pred) ** 2) / np.sum((y_test - np.mean(y_test)) ** 2))
    mae = np.mean(np.abs(y_test - y_pred))

    # Break-even table
    coefs = pd.Series(model.coef_, index=X.columns)
    penalty_rate = abs(coefs['Sales_x_Discount'])
    threshold_rows = []
    for sub in sorted(df['Sub-Category'].unique()):
        base_margin = coefs['Sales'] + coefs[f'Sales_x_Sub-Category_{sub}']
        breakeven_disc = max(0.0, base_margin / penalty_rate)
        avg_disc = df[df['Sub-Category'] == sub]['Discount'].mean()
        act_profit = df[df['Sub-Category'] == sub]['Profit'].sum()
        threshold_rows.append({
            'Sub-Category': sub,
            'Est. Base Margin (%)': round(base_margin * 100, 1),
            'Max Safe Discount (%)': round(breakeven_disc * 100, 1),
            'Current Avg Discount (%)': round(avg_disc * 100, 1),
            'Status': '⚠️ Over-Discounted' if avg_disc > breakeven_disc else '✅ Healthy',
            'Actual Profit ($)': round(act_profit, 2)
        })
    board_table = pd.DataFrame(threshold_rows).sort_values('Actual Profit ($)')
    return df, X.columns, model, r2, mae, board_table

df, feature_cols, linear_model, r2, mae, board_table = load_and_train()

# ---------------------------------------------------------
# 4. SIDEBAR CONTROLS FOR BOARD SCENARIO SIMULATION
# ---------------------------------------------------------
st.sidebar.header("🎛️ Board Policy Controls")
cap_pct = st.sidebar.slider(
    "Maximum Discount Cap (%)",
    min_value=0, max_value=80, value=15, step=5,
    help="Simulates capping all store discounts at this maximum percentage."
)
cap_rate = cap_pct / 100.0

region_filter = st.sidebar.selectbox(
    "Filter by Region",
    options=['All Regions'] + sorted(df['Region'].unique().tolist())
)

segment_filter = st.sidebar.multiselect(
    "Filter by Customer Segment",
    options=sorted(df['Segment'].unique().tolist()),
    default=sorted(df['Segment'].unique().tolist())
)

st.sidebar.markdown("---")
st.sidebar.caption(f"**Linear Model Diagnostics**\n- Test $R^2$ Score: **{r2:.3f}**\n- Mean Abs. Error: **${mae:.2f}**")

# ---------------------------------------------------------
# 5. RUN SIMULATION
# ---------------------------------------------------------
df_sim = df.copy()
df_sim['Discount'] = np.minimum(df_sim['Discount'], cap_rate)
X_sim = build_features(df_sim).reindex(columns=feature_cols, fill_value=0.0)
df_sim['Predicted_Profit'] = linear_model.predict(X_sim)

if region_filter != 'All Regions':
    df_sim = df_sim[df_sim['Region'] == region_filter]
if segment_filter:
    df_sim = df_sim[df_sim['Segment'].isin(segment_filter)]

# ---------------------------------------------------------
# 6. MAIN DASHBOARD LAYOUT
# ---------------------------------------------------------
st.title("📊 Superstore Executive Performance & Discount Simulator")
st.markdown(f"Interactive unit-economics simulation powered by a regularized Linear Regression model (**Region:** `{region_filter}` | **Max Discount Cap:** `{cap_pct}%`).")

# Top KPI Cards
total_sales = df_sim['Sales'].sum()
actual_profit = df_sim['Profit'].sum()
sim_profit = df_sim['Predicted_Profit'].sum()
profit_delta = sim_profit - actual_profit
sim_margin = (sim_profit / total_sales * 100) if total_sales > 0 else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Revenue", f"${total_sales:,.0f}")
c2.metric("Actual Historical Profit", f"${actual_profit:,.0f}", f"{(actual_profit/total_sales*100):.1f}% Margin" if total_sales else "0%")
c3.metric(f"Simulated Profit ({cap_pct}% Cap)", f"${sim_profit:,.0f}", f"{profit_delta:+,.0f} vs Actual")
c4.metric("Projected Net Margin", f"{sim_margin:.1f}%", f"{(sim_margin - (actual_profit/total_sales*100)):+.1f} pts" if total_sales else "0 pts")

st.markdown("---")

# Row 1 Charts
col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Sub-Category Profit: Actual vs. Capped Policy")
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    sub_comp = df_sim.groupby('Sub-Category')[['Profit', 'Predicted_Profit']].sum().sort_values('Profit')
    sub_comp.plot(kind='barh', ax=ax1, color=['#95a5a6', '#2ecc71'])
    ax1.axvline(0, color='black', linewidth=0.8)
    ax1.set_xlabel("Profit ($)")
    ax1.legend(["Break-Even", "Actual Profit", f"Simulated ({cap_pct}% Cap)"])
    st.pyplot(fig1)

with col2:
    st.subheader("2. Bottom 8 States Turnaround Impact")
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    state_comp = df_sim.groupby('State')[['Profit', 'Predicted_Profit']].sum().sort_values('Profit').head(8)
    state_comp.plot(kind='bar', ax=ax2, color=['#e74c3c', '#3498db'])
    ax2.axhline(0, color='black', linewidth=0.8)
    ax2.set_ylabel("Profit ($)")
    ax2.tick_params(axis='x', rotation=35)
    ax2.legend(["Break-Even", "Actual Profit", f"Simulated ({cap_pct}% Cap)"])
    st.pyplot(fig2)

# Row 2 Charts
col3, col4 = st.columns(2)

with col3:
    st.subheader("3. Linear Margin Erosion Curve")
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    sample_plot = df_sim.sample(min(1000, len(df_sim)), random_state=42)
    sns.regplot(
        data=sample_plot, x='Discount', y='Predicted_Profit', ax=ax3,
        scatter_kws={'alpha': 0.3, 'color': '#34495e'}, line_kws={'color': '#e74c3c'}
    )
    ax3.axhline(0, color='black', linestyle='--')
    ax3.set_xlabel("Applied Discount Rate")
    ax3.set_ylabel("Predicted Order Profit ($)")
    st.pyplot(fig3)

with col4:
    st.subheader("4. Simulated Profit Margin (%) by Segment")
    fig4, ax4 = plt.subplots(figsize=(8, 5))
    seg_comp = df_sim.groupby('Segment')[['Sales', 'Predicted_Profit']].sum()
    seg_comp['Margin (%)'] = (seg_comp['Predicted_Profit'] / seg_comp['Sales']) * 100
    seg_comp['Margin (%)'].plot(kind='bar', ax=ax4, color=['#9b59b6', '#1abc9c', '#f39c12'])
    ax4.set_ylabel("Profit Margin (%)")
    ax4.tick_params(axis='x', rotation=0)
    st.pyplot(fig4)

# Bottom Table: Break-Even Thresholds
st.markdown("---")
st.subheader("📋 Board Policy Table: Break-Even Discount Thresholds by Sub-Category")
st.dataframe(board_table, use_container_width=True, hide_index=True)

csv_export = board_table.to_csv(index=False).encode('utf-8')
st.download_button(
    label="⬇️ Download Break-Even Policy Table (CSV)",
    data=csv_export,
    file_name="Superstore_Breakeven_Discount_Policy.csv",
    mime="text/csv"
)