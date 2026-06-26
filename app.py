# ============================================================
# Operations & SCM Dashboard — Streamlit App
# Ferdy Febrian Iskandar
# Projects: LPG Distribution + Demand Forecasting + RFM
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Ops & SCM Dashboard | Ferdy Febrian Iskandar",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Sidebar ───────────────────────────────────────────────────
st.sidebar.image("https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white")
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio("Select Analysis", [
    "🏠 Overview",
    "🛢️ LPG Distribution Efficiency",
    "📈 Demand Forecasting",
    "👥 RFM Customer Segmentation"
])
st.sidebar.markdown("---")
st.sidebar.markdown("**Ferdy Febrian Iskandar**")
st.sidebar.markdown("📧 iskandarferdy559@gmail.com")
st.sidebar.markdown("[LinkedIn](https://linkedin.com/in/ferdy-febrian-iskandar) | [GitHub](https://github.com/Ferdyfi24) | [Medium](https://medium.com/@iskandarferdy559)")

# ── Data Generation (shared) ─────────────────────────────────
@st.cache_data
def generate_data():
    np.random.seed(42)
    MONTHS = pd.date_range(start='2024-12-01', end='2026-05-01', freq='MS')
    RETAILERS = [f'Toko_{i:02d}' for i in range(1, 26)]
    BUYERS    = [f'Buyer_{i:03d}' for i in range(1, 226)]
    AREAS = {'Area_A': RETAILERS[:8], 'Area_B': RETAILERS[8:17], 'Area_C': RETAILERS[17:]}
    AREA_MAP = {s: a for a, shops in AREAS.items() for s in shops}
    AREA_BASE = {'Area_A': 55, 'Area_B': 38, 'Area_C': 22}
    SEASONAL = {12:1.15,1:1.18,2:1.10,3:1.00,4:0.95,5:0.92,6:0.90,7:0.88,8:0.90,9:0.95,10:1.00,11:1.08}

    rows = []
    for month in MONTHS:
        sf = SEASONAL[month.month]
        for shop in RETAILERS:
            area = AREA_MAP[shop]
            base = AREA_BASE[area]
            demand    = max(5, int(np.random.normal(base*sf, base*0.18)))
            fulfilled = min(demand, int(demand*np.random.uniform(0.88, 1.0)))
            returns   = max(0, int(fulfilled*np.random.uniform(0.002, 0.009)))
            del_days  = max(1, int(np.random.normal(1.5 if area=='Area_A' else 2.2 if area=='Area_B' else 3.1, 0.6)))
            rows.append({'month':month,'retailer':shop,'area':area,
                         'demand_qty':demand,'fulfilled_qty':fulfilled,
                         'return_qty':returns,'delivery_days':del_days,
                         'fulfillment_rate':round(fulfilled/demand*100,2)})
    df = pd.DataFrame(rows)

    # Transactions for RFM
    ACCOUNT_TYPE = {a:'Retailer' for a in RETAILERS}
    ACCOUNT_TYPE.update({a:'Individual' for a in BUYERS})
    ALL = RETAILERS + BUYERS
    tx_rows = []
    for acc in ALL:
        is_ret = acc in RETAILERS
        active = np.random.choice(MONTHS, size=np.random.randint(12 if is_ret else 3, len(MONTHS)+1 if is_ret else 12), replace=False)
        for month in active:
            qty = int(np.random.normal(75,20)) if is_ret else np.random.choice([1,2,3],p=[0.6,0.3,0.1])
            tx_rows.append({'account_id':acc,'type':ACCOUNT_TYPE[acc],
                            'date':month+pd.Timedelta(days=np.random.randint(1,28)),'qty':max(1,qty)})
    tx = pd.DataFrame(tx_rows)
    tx['date'] = pd.to_datetime(tx['date'])
    return df, tx

df, tx = generate_data()

# ══════════════════════════════════════════════════════════════
# PAGE 1: OVERVIEW
# ══════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.title("🛢️ Operations & SCM Analytics Dashboard")
    st.markdown("**Pertamina-Authorized LPG 3kg Sub-Agent | Tanah Datar, West Sumatra | Dec 2024 – May 2026**")
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Accounts", "250", "25 retailers + 225 buyers")
    col2.metric("Avg Monthly Volume", "~2,000 cyl", "across all accounts")
    col3.metric("Avg Fulfillment Rate", f"{df['fulfillment_rate'].mean():.1f}%")
    col4.metric("Return Rate Benchmark", "≤0.5%", "per cycle")

    st.markdown("---")
    st.subheader("📌 About This Dashboard")
    st.markdown("""
    This dashboard presents three interconnected operational analyses based on real distribution experience:

    | Module | Description |
    |--------|-------------|
    | 🛢️ **LPG Distribution Efficiency** | Demand vs fulfillment tracking, return rate analysis, delivery speed by area |
    | 📈 **Demand Forecasting** | SMA, WMA, SES comparison with MAE/MAPE accuracy metrics |
    | 👥 **RFM Customer Segmentation** | K-Means clustering of 250 accounts into actionable segments |

    **Built with:** Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Streamlit
    """)

# ══════════════════════════════════════════════════════════════
# PAGE 2: LPG DISTRIBUTION
# ══════════════════════════════════════════════════════════════
elif page == "🛢️ LPG Distribution Efficiency":
    st.title("🛢️ LPG Distribution Efficiency Analysis")
    st.markdown("**Dec 2024 – May 2026 | 250 Accounts | ~2,000 cylinders/month**")
    st.markdown("---")

    # Filters
    area_filter = st.multiselect("Filter by Area", ['Area_A','Area_B','Area_C'], default=['Area_A','Area_B','Area_C'])
    filtered = df[df['area'].isin(area_filter)]

    # KPIs
    col1,col2,col3,col4 = st.columns(4)
    col1.metric("Total Demand", f"{filtered['demand_qty'].sum():,} cyl")
    col2.metric("Total Fulfilled", f"{filtered['fulfilled_qty'].sum():,} cyl")
    col3.metric("Avg Fulfillment", f"{filtered['fulfillment_rate'].mean():.1f}%")
    ret_rate = filtered['return_qty'].sum()/filtered['fulfilled_qty'].sum()*100
    col4.metric("Return Rate", f"{ret_rate:.2f}%", delta=f"{ret_rate-0.5:.2f}% vs benchmark", delta_color="inverse")

    st.markdown("---")

    # Plot: Monthly demand vs fulfillment
    monthly = filtered.groupby('month')[['demand_qty','fulfilled_qty','return_qty']].sum().reset_index()
    fig, ax = plt.subplots(figsize=(12,4))
    x = range(len(monthly))
    ax.bar(x, monthly['demand_qty'], color='#90CAF9', label='Demand', width=0.4)
    ax.bar([i+0.4 for i in x], monthly['fulfilled_qty'], color='#1565C0', label='Fulfilled', width=0.4)
    ax.set_xticks([i+0.2 for i in x])
    ax.set_xticklabels([m.strftime('%b %Y') for m in monthly['month']], rotation=45, fontsize=8)
    ax.set_title('Monthly Demand vs Fulfillment', fontweight='bold')
    ax.legend(); ax.grid(axis='y', alpha=0.3); ax.spines[['top','right']].set_visible(False)
    st.pyplot(fig); plt.close()

    col1, col2 = st.columns(2)
    with col1:
        # Return rate by area
        ret_area = filtered.groupby('area').agg(f=('fulfilled_qty','sum'),r=('return_qty','sum')).reset_index()
        ret_area['rate'] = ret_area['r']/ret_area['f']*100
        fig2, ax2 = plt.subplots(figsize=(5,4))
        colors = ['#1565C0','#FB8C00','#43A047'][:len(ret_area)]
        ax2.bar(ret_area['area'], ret_area['rate'], color=colors)
        ax2.axhline(0.5, color='red', linestyle='--', label='Benchmark 0.5%')
        ax2.set_title('Return Rate by Area (%)', fontweight='bold')
        ax2.legend(); ax2.spines[['top','right']].set_visible(False)
        st.pyplot(fig2); plt.close()

    with col2:
        # Delivery days box
        fig3, ax3 = plt.subplots(figsize=(5,4))
        areas_sel = [a for a in ['Area_A','Area_B','Area_C'] if a in area_filter]
        data_box = [filtered[filtered['area']==a]['delivery_days'].values for a in areas_sel]
        bp = ax3.boxplot(data_box, labels=areas_sel, patch_artist=True)
        for patch, c in zip(bp['boxes'], ['#1565C0','#FB8C00','#43A047'][:len(areas_sel)]):
            patch.set_facecolor(c); patch.set_alpha(0.7)
        ax3.set_title('Delivery Time Distribution (days)', fontweight='bold')
        ax3.spines[['top','right']].set_visible(False)
        st.pyplot(fig3); plt.close()

# ══════════════════════════════════════════════════════════════
# PAGE 3: DEMAND FORECASTING
# ══════════════════════════════════════════════════════════════
elif page == "📈 Demand Forecasting":
    st.title("📈 LPG Demand Forecasting")
    st.markdown("**Comparing SMA, WMA, and SES forecasting methods**")
    st.markdown("---")

    alpha = st.slider("SES Alpha (smoothing factor)", 0.1, 0.9, 0.4, 0.05)
    area_sel = st.selectbox("Select Area", ['All Areas','Area_A','Area_B','Area_C'])

    if area_sel == 'All Areas':
        monthly = df.groupby('month')['demand_qty'].sum().reset_index()
    else:
        monthly = df[df['area']==area_sel].groupby('month')['demand_qty'].sum().reset_index()
    monthly.columns = ['month','actual']

    monthly['SMA_3'] = monthly['actual'].rolling(3).mean().round(0)
    def wma(s): 
        r=[np.nan]*len(s)
        for i in range(2,len(s)): r[i]=s.iloc[i]*0.5+s.iloc[i-1]*0.3+s.iloc[i-2]*0.2
        return pd.Series(r,index=s.index)
    monthly['WMA_3'] = wma(monthly['actual']).round(0)
    ses=[monthly['actual'].iloc[0]]
    for i in range(1,len(monthly)): ses.append(alpha*monthly['actual'].iloc[i]+(1-alpha)*ses[-1])
    monthly['SES'] = [round(x,0) for x in ses]

    valid = monthly.dropna()
    def mae(a,f): return round(np.mean(np.abs(a-f)),1)
    def mape(a,f): return round(np.mean(np.abs((a-f)/a))*100,2)

    col1,col2,col3 = st.columns(3)
    col1.metric("SMA-3 MAE", mae(valid['actual'],valid['SMA_3']))
    col2.metric("WMA-3 MAE", mae(valid['actual'],valid['WMA_3']))
    col3.metric("SES MAE", mae(valid['actual'],valid['SES']))

    fig, ax = plt.subplots(figsize=(12,5))
    ax.plot(monthly['month'], monthly['actual'], 'o-', color='#1565C0', linewidth=2.2, label='Actual')
    ax.plot(monthly['month'], monthly['SMA_3'], '--', color='#FB8C00', linewidth=1.6, label='SMA-3')
    ax.plot(monthly['month'], monthly['WMA_3'], '--', color='#43A047', linewidth=1.6, label='WMA-3')
    ax.plot(monthly['month'], monthly['SES'],   '--', color='#8E24AA', linewidth=1.6, label=f'SES (α={alpha})')
    ax.set_title(f'Demand Forecasting — {area_sel}', fontweight='bold')
    ax.legend(); ax.grid(alpha=0.3); ax.spines[['top','right']].set_visible(False)
    st.pyplot(fig); plt.close()

    mapes = [mape(valid['actual'],valid[m]) for m in ['SMA_3','WMA_3','SES']]
    best = ['SMA-3','WMA-3','SES'][mapes.index(min(mapes))]
    st.success(f"✅ Best method for {area_sel}: **{best}** (MAPE: {min(mapes):.2f}%)")

# ══════════════════════════════════════════════════════════════
# PAGE 4: RFM SEGMENTATION
# ══════════════════════════════════════════════════════════════
elif page == "👥 RFM Customer Segmentation":
    st.title("👥 RFM Customer Segmentation")
    st.markdown("**K-Means Clustering of 250 LPG Distribution Accounts**")
    st.markdown("---")

    @st.cache_data
    def compute_rfm(tx):
        ref = tx['date'].max() + pd.Timedelta(days=1)
        rfm = tx.groupby('account_id').agg(
            Recency=('date', lambda x: (ref-x.max()).days),
            Frequency=('date','count'),
            Monetary=('qty','sum')
        ).reset_index()
        rfm['R'] = pd.qcut(rfm['Recency'],5,labels=[5,4,3,2,1]).astype(int)
        rfm['F'] = pd.qcut(rfm['Frequency'].rank(method='first'),5,labels=[1,2,3,4,5]).astype(int)
        rfm['M'] = pd.qcut(rfm['Monetary'].rank(method='first'),5,labels=[1,2,3,4,5]).astype(int)
        rfm['RFM_total'] = rfm['R']+rfm['F']+rfm['M']
        scaled = StandardScaler().fit_transform(rfm[['Recency','Frequency','Monetary']])
        km = KMeans(n_clusters=4, random_state=42, n_init=10)
        rfm['Cluster'] = km.fit_predict(scaled)
        rank = rfm.groupby('Cluster')['RFM_total'].mean().rank(ascending=False).astype(int)
        lmap = {c:['Champions','Loyal Customers','At Risk','Lost/Inactive'][r-1] for c,r in rank.items()}
        rfm['Segment'] = rfm['Cluster'].map(lmap)
        return rfm

    rfm = compute_rfm(tx)
    seg_colors = {'Champions':'#1565C0','Loyal Customers':'#43A047','At Risk':'#FB8C00','Lost/Inactive':'#E53935'}

    col1,col2,col3,col4 = st.columns(4)
    for col, seg in zip([col1,col2,col3,col4], ['Champions','Loyal Customers','At Risk','Lost/Inactive']):
        cnt = len(rfm[rfm['Segment']==seg])
        col.metric(seg, f"{cnt} accounts", f"{cnt/len(rfm)*100:.1f}%")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(5,5))
        counts = rfm['Segment'].value_counts()
        colors = [seg_colors[s] for s in counts.index]
        ax.pie(counts, labels=counts.index, colors=colors, autopct='%1.1f%%', startangle=140)
        ax.set_title('Segment Distribution', fontweight='bold')
        st.pyplot(fig); plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(6,5))
        for seg, color in seg_colors.items():
            sub = rfm[rfm['Segment']==seg]
            ax.scatter(sub['Frequency'], sub['Monetary'], c=color, label=seg, alpha=0.6, s=40)
        ax.set_xlabel('Frequency'); ax.set_ylabel('Monetary (cylinders)')
        ax.set_title('Frequency vs Monetary by Segment', fontweight='bold')
        ax.legend(fontsize=8); ax.grid(alpha=0.25); ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close()

    st.markdown("---")
    st.subheader("📋 Recommended Actions by Segment")
    actions = {
        'Champions':       '🏆 Prioritize fast delivery SLA; offer loyalty pricing',
        'Loyal Customers': '✅ Maintain regular contact; upsell larger order packages',
        'At Risk':         '⚠️ Re-engage with proactive outreach; investigate drop-off cause',
        'Lost/Inactive':   '❌ Assess re-activation feasibility; reallocate quota to active accounts'
    }
    for seg, action in actions.items():
        st.markdown(f"**{seg}:** {action}")

    seg_filter = st.selectbox("View accounts by segment", ['All'] + list(seg_colors.keys()))
    if seg_filter == 'All':
        st.dataframe(rfm[['account_id','Recency','Frequency','Monetary','Segment']].sort_values('Segment'), use_container_width=True)
    else:
        st.dataframe(rfm[rfm['Segment']==seg_filter][['account_id','Recency','Frequency','Monetary']].sort_values('Monetary', ascending=False), use_container_width=True)
