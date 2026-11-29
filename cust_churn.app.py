from pathlib import Path
import json

import pandas as pd
import plotly.express as px
import streamlit as st

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Telco Customer Churn Analysis Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("Telco Customer Churn Analysis Dashboard")
st.caption(
    "Customer segmentation menggunakan K-Prototypes "
    "dan analisis keterkaitannya dengan customer churn."
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------
@st.cache_data
def load_data():
    clustered_path = DATA_DIR / "telco_clustered_data.csv"
    summary_path = DATA_DIR / "cluster_summary.csv"
    churn_path = DATA_DIR / "churn_profile.csv"
    categorical_path = DATA_DIR / "categorical_profile.csv"
    statistics_path = DATA_DIR / "statistical_results.json"

    required_files = [
        clustered_path,
        summary_path,
        churn_path,
        categorical_path,
        statistics_path,
    ]

    missing_files = [p.name for p in required_files if not p.exists()]
    if missing_files:
        raise FileNotFoundError(
            "File berikut belum ditemukan di folder data/: "
            + ", ".join(missing_files)
        )

    clustered = pd.read_csv(clustered_path)
    summary = pd.read_csv(summary_path, index_col=0).reset_index()
    churn = pd.read_csv(churn_path, index_col=0).reset_index()
    categorical = pd.read_csv(categorical_path, index_col=[0, 1])
    with open(statistics_path, "r", encoding="utf-8") as f:
        statistics = json.load(f)

    # Standardize cluster column names after reading index columns
    summary = summary.rename(columns={summary.columns[0]: "Cluster"})
    churn = churn.rename(columns={churn.columns[0]: "Cluster"})
    categorical.index = categorical.index.set_names(["Feature", "Cluster"])
    categorical = categorical.reset_index()

    clustered["Cluster"] = clustered["Cluster"].astype(str)
    summary["Cluster"] = summary["Cluster"].astype(str)
    churn["Cluster"] = churn["Cluster"].astype(str)
    categorical["Cluster"] = categorical["Cluster"].astype(str)

    return clustered, summary, churn, categorical, statistics


try:
    clustered_data, cluster_summary, churn_profile, categorical_profile, stats = load_data()
except Exception as error:
    st.error(f"Gagal memuat data dashboard: {error}")
    st.info(
        "Pastikan kelima file hasil export berada di dalam folder "
        "'data' yang sejajar dengan app.py."
    )
    st.stop()


# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------
page = st.sidebar.radio(
    "Navigasi Dashboard",
    [
        "Overview",
        "Customer Segmentation",
        "Churn Analysis",
        "Business Insights",
    ],
)

cluster_order = sorted(clustered_data["Cluster"].unique())


# ---------------------------------------------------------
# OVERVIEW
# ---------------------------------------------------------
if page == "Overview":
    st.header("Overview")

    total_customers = len(clustered_data)
    total_churn = (clustered_data["Churn"] == "Yes").sum()
    overall_churn_rate = total_churn / total_customers * 100
    total_clusters = clustered_data["Cluster"].nunique()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{total_customers:,}")
    c2.metric("Total Clusters", total_clusters)
    c3.metric("Churn Customers", f"{total_churn:,}")
    c4.metric("Overall Churn Rate", f"{overall_churn_rate:.2f}%")

    left, right = st.columns(2)

    with left:
        churn_counts = (
            clustered_data["Churn"]
            .value_counts()
            .rename_axis("Churn")
            .reset_index(name="Customers")
        )
        fig = px.pie(
            churn_counts,
            names="Churn",
            values="Customers",
            hole=0.55,
            title="Customer Churn Distribution",
            color="Churn",
            color_discrete_map={"No": "#299D91", "Yes": "#E87979"},
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        cluster_counts = (
            clustered_data["Cluster"]
            .value_counts()
            .sort_index()
            .rename_axis("Cluster")
            .reset_index(name="Customers")
        )
        fig = px.bar(
            cluster_counts,
            x="Cluster",
            y="Customers",
            color="Cluster",
            text="Customers",
            title="Customer Distribution by Cluster",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cluster Summary")
    st.dataframe(cluster_summary, use_container_width=True, hide_index=True)


# ---------------------------------------------------------
# CUSTOMER SEGMENTATION
# ---------------------------------------------------------
elif page == "Customer Segmentation":
    st.header("Customer Segmentation")
    st.write(
        "Halaman ini menampilkan karakteristik numerik dan kategorik "
        "dari setiap cluster hasil K-Prototypes."
    )

    st.subheader("Numerical Profile")
    numeric_profile_cols = [
        col for col in
        ["Avg_Tenure", "Avg_MonthlyCharges", "Avg_TotalCharges"]
        if col in cluster_summary.columns
    ]

    if numeric_profile_cols:
        selected_metric = st.selectbox(
            "Pilih variabel numerik",
            numeric_profile_cols,
            format_func=lambda x: {
                "Avg_Tenure": "Average Tenure",
                "Avg_MonthlyCharges": "Average Monthly Charges",
                "Avg_TotalCharges": "Average Total Charges",
            }.get(x, x),
        )
        fig = px.bar(
            cluster_summary,
            x="Cluster",
            y=selected_metric,
            color="Cluster",
            text_auto=".2f",
            title=f"{selected_metric.replace('_', ' ')} by Cluster",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(cluster_summary, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Categorical Profile")

    available_features = sorted(categorical_profile["Feature"].dropna().unique())
    if available_features:
        selected_feature = st.selectbox(
            "Pilih variabel kategorik",
            available_features,
        )
        feature_data = categorical_profile[
            categorical_profile["Feature"] == selected_feature
        ].copy()

        category_columns = [
            col for col in feature_data.columns
            if col not in ["Feature", "Cluster"]
        ]
        long_data = feature_data.melt(
            id_vars=["Feature", "Cluster"],
            value_vars=category_columns,
            var_name="Category",
            value_name="Percentage",
        )
        long_data["Percentage"] = pd.to_numeric(
            long_data["Percentage"], errors="coerce"
        )

        fig = px.bar(
            long_data,
            x="Cluster",
            y="Percentage",
            color="Category",
            barmode="stack",
            text_auto=".1f",
            title=f"{selected_feature} Composition by Cluster",
        )
        fig.update_layout(yaxis_title="Percentage (%)")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(long_data, use_container_width=True, hide_index=True)


# ---------------------------------------------------------
# CHURN ANALYSIS
# ---------------------------------------------------------
elif page == "Churn Analysis":
    st.header("Churn Analysis")
    st.write(
        "Analisis ini membandingkan tingkat churn historis antarcluster "
        "serta menampilkan hasil uji hubungan antara cluster dan churn."
    )

    total_churn = (clustered_data["Churn"] == "Yes").sum()
    total_customers = len(clustered_data)
    overall_rate = total_churn / total_customers * 100

    a, b, c = st.columns(3)
    a.metric("Overall Churn Rate", f"{overall_rate:.2f}%")
    b.metric("Chi-Square Statistic", f"{stats['chi_square']:.3f}")
    c.metric("Cramér's V", f"{stats['cramers_v']:.3f}")

    st.subheader("Churn Rate by Cluster")
    fig = px.bar(
        churn_profile,
        x="Cluster",
        y="Churn_Rate",
        color="Churn_Rate",
        color_continuous_scale="Reds",
        text_auto=".2f",
        title="Churn Rate Across Customer Clusters",
    )
    fig.update_layout(yaxis_title="Churn Rate (%)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Churn Profile")
    st.dataframe(churn_profile, use_container_width=True, hide_index=True)

    st.subheader("Chi-Square Test Results")
    p_value = stats["p_value"]
    st.write(f"**P-value:** {p_value:.4e}")
    st.write(f"**Degrees of freedom:** {stats['degrees_of_freedom']}")
    st.write(
        f"**Minimum expected frequency:** "
        f"{stats['minimum_expected_frequency']:.2f}"
    )
    st.write(
        f"**Expected frequencies below 5:** "
        f"{stats['expected_frequency_below_5']}"
    )

    if p_value < 0.05:
        st.success(
            "Terdapat hubungan statistik yang signifikan antara cluster "
            "dan status churn (p-value < 0,05)."
        )
    else:
        st.info(
            "Belum terdapat bukti hubungan statistik yang signifikan "
            "antara cluster dan status churn."
        )

    st.caption(
        "Catatan: hubungan statistik tidak menunjukkan hubungan sebab-akibat. "
        "Churn rate merupakan gambaran historis pada masing-masing cluster."
    )


# ---------------------------------------------------------
# BUSINESS INSIGHTS
# ---------------------------------------------------------
elif page == "Business Insights":
    st.header("Business Insights")
    st.write(
        "Interpretasi dan rekomendasi berikut disusun berdasarkan "
        "karakteristik cluster serta tingkat churn yang teramati."
    )

    cluster_labels = {
        "0": "High-Risk Monthly Customers",
        "1": "Long-Term Premium Customers",
        "2": "Basic Non-Internet Customers",
    }

    recommendations = {
        "0": (
            "Cluster ini memiliki masa berlangganan relatif pendek dan "
            "proporsi kontrak month-to-month yang tinggi. Tingkat churn "
            "historisnya juga paling tinggi. Prioritaskan program retensi "
            "pelanggan baru, evaluasi pengalaman layanan, dan tawarkan "
            "insentif perpindahan ke kontrak jangka panjang."
        ),
        "1": (
            "Cluster ini memiliki masa berlangganan panjang dan rata-rata "
            "tagihan bulanan serta total tagihan yang tinggi. Pertahankan "
            "loyalitas melalui kualitas layanan, program apresiasi pelanggan, "
            "dan penawaran tambahan yang relevan."
        ),
        "2": (
            "Cluster ini didominasi pelanggan tanpa layanan internet dengan "
            "rata-rata tagihan bulanan relatif rendah. Pertahankan paket "
            "dasar yang terjangkau dan tawarkan layanan tambahan secara "
            "selektif sesuai kebutuhan pelanggan."
        ),
    }

    for cluster in cluster_order:
        cluster_key = str(cluster)
        row = churn_profile[
            churn_profile["Cluster"] == cluster_key
        ]

        churn_rate = (
            float(row["Churn_Rate"].iloc[0])
            if not row.empty else float("nan")
        )

        label = cluster_labels.get(
            cluster_key, f"Customer Cluster {cluster_key}"
        )

        with st.expander(
            f"Cluster {cluster_key} — {label}",
            expanded=(cluster_key == "0"),
        ):
            st.metric("Historical Churn Rate", f"{churn_rate:.2f}%")
            st.write(recommendations.get(
                cluster_key,
                "Tinjau karakteristik cluster ini untuk menyusun strategi "
                "retensi yang sesuai."
            ))

    st.warning(
        "Rekomendasi merupakan implikasi bisnis dari pola deskriptif "
        "dan asosiasi yang ditemukan, bukan bukti bahwa karakteristik "
        "tertentu menyebabkan pelanggan melakukan churn."
    )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.sidebar.divider()
st.sidebar.caption("Telco Customer Churn Analysis")
st.sidebar.caption("K-Prototypes Customer Segmentation")
