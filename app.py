import streamlit as st
import pandas as pd
import numpy as np
import re
import unicodedata
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Water Usage Dashboard", layout="wide")

st.markdown("""
<style>
    .block-container { padding-top: 2rem; }
    .stApp { background-color: #F4F7F5; }
    h1, h2, h3 {
        color: #2D4A3E !important;
        font-family: 'Helvetica Neue', sans-serif;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        background-color: #FFFFFF;
        border: 1px solid #D1D8D6;
        border-radius: 8px;
        padding: 0 24px;
        color: #4A5D5D;
        font-weight: 600;
        box-shadow: 0 2px 5px rgba(0,0,0,0.02);
        transition: all 0.2s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        border-color: #7A9E7E;
        color: #2D4A3E;
    }
    .stTabs [aria-selected="true"] {
        background-color: #2D4A3E !important;
        color: #FFFFFF !important;
        border-color: #2D4A3E !important;
        box-shadow: 0 4px 10px rgba(45, 74, 62, 0.2);
    }
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {
        display: none;
    }

    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E0E6E4;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.02);
        text-align: center;
    }
    div[data-testid="stMetric"] label {
        color: #6A7C7C !important;
        font-weight: 600;
        font-size: 14px;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #D97736 !important;
        font-weight: 700;
    }

    .custom-svg-table {
        width: 100%;
        table-layout: fixed;
        border-collapse: collapse;
        font-family: sans-serif;
    }
    .custom-svg-table th {
        border-bottom: 2px solid #D1D8D6;
        text-align: left;
        padding: 10px;
        color: #2D4A3E;
    }
    .custom-svg-table td {
        border-bottom: 1px solid #E8EDEA;
        padding: 10px;
        font-size: 13px;
        font-weight: 600;
        color: #4A5D5D;
        vertical-align: middle;
    }
    .bar-col { width: 45%; }
</style>
""", unsafe_allow_html=True)


def clean_text(val):
    if pd.isna(val):
        return ""

    s = str(val)
    s = unicodedata.normalize("NFKD", s)
    s = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def process_headers(df_raw):
    """
    The workbook stores the questionnaire across rows 1-2 and responses
    from row 3 onward. Detect the first respondent ID rather than relying
    on a misspelled header or an old ID format.
    """
    data_start = None

    for i in range(len(df_raw)):
        first_value = df_raw.iloc[i, 0] if df_raw.shape[1] else None
        candidate = clean_text(first_value).upper()
        if re.fullmatch(r"R\d{5}", candidate):
            data_start = i
            break

    if data_start is None:
        raise ValueError(
            "Could not identify the first respondent row. "
            "Expected respondent IDs in the first column in the format R00001."
        )

    if data_start < 1:
        raise ValueError("The questionnaire header rows could not be identified.")

    header_rows = df_raw.iloc[:data_start]
    cols = []

    for j in range(len(df_raw.columns)):
        pieces = []
        for i in range(len(header_rows)):
            value = clean_text(header_rows.iloc[i, j])
            if value and value.lower() != "nan":
                pieces.append(value)

        # Preserve subquestion labels when the main heading is blank.
        col_name = " | ".join(pieces) if pieces else f"UNLABELED_COLUMN_{j + 1}"
        cols.append(re.sub(r"\s+", " ", col_name).strip())

    seen = {}
    unique_cols = []
    for name in cols:
        seen[name] = seen.get(name, 0) + 1
        unique_cols.append(name if seen[name] == 1 else f"{name}_{seen[name]}")

    df = df_raw.iloc[data_start:].copy()
    df.columns = unique_cols
    return df.reset_index(drop=True)

def find_col(df, keywords, fallback=None):
    for c in df.columns:
        cu = c.upper()
        if all(k.upper() in cu for k in keywords):
            return c
    return fallback


def parse_daily_liters(val):
    s = clean_text(val).upper()

    if s == "":
        return np.nan

    nums = re.findall(r"\d+", s.replace(",", ""))

    if not nums:
        return np.nan

    if "MORE THAN 300" in s:
        return 350.0

    if "LESS THAN 50" in s:
        return 25.0

    if len(nums) >= 2:
        return (float(nums[0]) + float(nums[1])) / 2.0

    return float(nums[0])


def parse_bill(val):
    s = clean_text(val).upper()

    if s == "" or "NO WATER BILL" in s:
        return np.nan

    if "ABOVE 1,000" in s or "ABOVE 1000" in s:
        return 1200.0

    nums = re.findall(r"\d[\d,]*", s)
    nums = [float(n.replace(",", "")) for n in nums]

    if not nums:
        return np.nan

    if len(nums) >= 2:
        return (nums[0] + nums[1]) / 2.0

    return nums[0]


def safe_value_counts(df, col_name, limit=None):
    if col_name not in df.columns:
        return pd.DataFrame(columns=["Label", "Count"])

    vals = [
        str(v).strip()
        for v in df[col_name].tolist()
        if str(v).strip() != "" and str(v).lower() != "nan"
    ]

    counts = {}
    for v in vals:
        counts[v] = counts.get(v, 0) + 1

    sorted_counts = sorted(
        counts.items(),
        key=lambda x: x[1],
        reverse=True
    )

    if limit:
        sorted_counts = sorted_counts[:limit]

    return pd.DataFrame(sorted_counts, columns=["Label", "Count"])


def make_svg_bar(value, max_value, color="#D97736"):
    pct = (value / max_value) * 100 if max_value > 0 else 0

    display_val = (
        f"{value:,.1f}" if isinstance(value, (float, np.floating))
        else f"{value:,}"
    )

    return f"""
    <div style="display:flex; align-items:center; width:100%;">
        <div style="
            flex-grow:1;
            background-color:#E8EDEA;
            border-radius:6px;
            height:20px;
            margin-right:15px;
            position:relative;">
            <div style="
                background-color:{color};
                width:{pct}%;
                height:100%;
                border-radius:6px;">
            </div>
        </div>
        <div style="
            width:60px;
            text-align:right;
            font-weight:600;
            font-size:14px;
            color:#4A5D5D;">
            {display_val}
        </div>
    </div>
    """


def render_svg_table(df, label_col, value_col, color="#D97736", title=None):
    """Render a readable horizontal bar chart instead of a table."""
    if df.empty:
        return

    chart_df = df[[label_col, value_col]].copy()
    chart_df[value_col] = pd.to_numeric(chart_df[value_col], errors="coerce")
    chart_df = chart_df.dropna(subset=[value_col]).sort_values(value_col)

    if chart_df.empty:
        return

    # Keep labels readable and prevent very long charts from becoming cramped.
    height = max(3.2, min(0.55 * len(chart_df) + 1.2, 10))
    fig, ax = plt.subplots(figsize=(10, height))
    bars = ax.barh(
        chart_df[label_col].astype(str),
        chart_df[value_col],
        color=color,
        edgecolor="white",
        height=0.68,
    )
    ax.set_xlabel(value_col, fontsize=10)
    if title:
        ax.set_title(title, fontsize=13, fontweight="bold", loc="left", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_alpha(0.25)
    ax.tick_params(axis="y", labelsize=9, length=0)
    ax.tick_params(axis="x", labelsize=9)
    ax.bar_label(bars, fmt="%.0f", padding=4, fontsize=9)
    ax.margins(x=0.12)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


activity_cols = [
    "DRINKING & COOKING",
    "BATHING",
    "LAUNDRY",
    "TOILET FLUSHING",
    "DISHWASHING",
    "CLEANING /MOPPING",
    "WATERING PLANTS",
    "CAR /VIHICLE WASHING",
    "ANIMAL CARE",
]

activity_labels = {
    "DRINKING & COOKING": "Drinking & Cooking",
    "BATHING": "Bathing",
    "LAUNDRY": "Laundry",
    "TOILET FLUSHING": "Toilet Flushing",
    "DISHWASHING": "Dishwashing",
    "CLEANING /MOPPING": "Cleaning / Mopping",
    "WATERING PLANTS": "Watering Plants",
    "CAR /VIHICLE WASHING": "Car / Vehicle Washing",
    "ANIMAL CARE": "Animal Care",
}


st.title("Data Mining-Based Household Water Usage Analysis")

st.markdown(
    """
    <p style='color:#6A7C7C; font-size:16px; margin-bottom:30px;'>
        Analysis and Visualization of Consumption Patterns in
        Bliss, Bunawan, Agusan del Sur
    </p>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("### Data Management")

uploaded = st.sidebar.file_uploader(
    "Upload Dataset (CSV or Excel)",
    type=["csv", "xlsx", "xls"],
)

if uploaded is None:
    st.info("No dataset loaded. Upload a CSV or Excel file to begin.")
    st.stop()

try:
    if uploaded.name.lower().endswith(".csv"):
        df_raw = pd.read_csv(uploaded, header=None)
    else:
        df_raw = pd.read_excel(uploaded, header=None)

except Exception as e:
    st.error(f"Could not read file: {e}")
    st.stop()

try:
    df = process_headers(df_raw)
except ValueError as e:
    st.error(str(e))
    st.stop()

for c in df.columns:
    if df[c].dtype == object:
        df[c] = df[c].apply(clean_text)

# Normalize confirmed typographical variants without changing response meaning.
for c in df.columns:
    if df[c].dtype == object:
        df[c] = df[c].replace({"STRONGLY AGRRE": "STRONGLY AGREE"})

# Normalize a confirmed punctuation-only duplicate in the water-source category.
source_col = find_col(df, ["PRIMARY SOURCE OF WATER"])
if source_col:
    df[source_col] = df[source_col].replace({
        "PIPED/TAP WATER(LWUA/WATER DISTRICT))": "PIPED/TAP WATER(LWUA/WATER DISTRICT)"
    })

# Validate respondent identifiers without deleting or silently changing records.
id_col = df.columns[0]
respondent_ids = df[id_col].astype(str).str.strip().str.upper()
expected_ids = [f"R{i:05d}" for i in range(1, len(df) + 1)]
duplicate_id_count = int(respondent_ids.duplicated().sum())
invalid_id_count = int((~respondent_ids.str.fullmatch(r"R\d{5}")).sum())
sequence_ok = respondent_ids.tolist() == expected_ids

st.sidebar.markdown("### Dataset Check")
st.sidebar.metric("Respondent records", len(df))
st.sidebar.metric("Duplicate IDs", duplicate_id_count)
if duplicate_id_count == 0 and invalid_id_count == 0 and sequence_ok:
    st.sidebar.success("IDs are valid and sequential.")
else:
    st.sidebar.warning(
        f"ID check: {invalid_id_count} invalid IDs, "
        f"{duplicate_id_count} duplicate IDs. "
        f"Sequential order: {'Yes' if sequence_ok else 'No'}."
    )


col_family = find_col(df, ["NUMBER OF LIVING"])
col_income = find_col(df, ["MONTHLY", "INCOME"])
col_source = find_col(df, ["PRIMARY SOURCE", "WATER"])
col_daily = find_col(df, ["AVERAGE DAILY HOUSEHOLD WATER"])
col_bill = find_col(df, ["AVERAGE MONTHLY WATER BILL"])
col_conserve = find_col(df, ["PRACTICE WATER CONSERVATION"])
col_practice = find_col(
    df,
    ["WHICH OF THE FOLLOWING WATER CONSERVATION"]
)

col_most_activity = find_col(
    df,
    ["WHICH", "ACTIVITY", "CONSUMES"]
)

col_shortage = find_col(df, ["EXPERIENCE WATER SHORTAGE"])


if col_daily:
    df["DailyLiters"] = df[col_daily].apply(parse_daily_liters)

if col_bill:
    df["MonthlyBill"] = df[col_bill].apply(parse_bill)

if col_daily:
    valid = df["DailyLiters"].dropna()

    if len(valid) >= 6:
        q1 = valid.quantile(0.33)
        q2 = valid.quantile(0.66)

        df["ConsumptionLevel"] = df["DailyLiters"].apply(
            lambda x: (
                np.nan if pd.isna(x)
                else "Low" if x <= q1
                else "Medium" if x <= q2
                else "High"
            )
        )

family_map = {
    "1-2 PERSON": 1.5,
    "3-4 PERSON": 3.5,
    "5-6 PERSON": 5.5,
    "7-8 PERSON": 7.5,
    "9 OR MORE": 9.5,
}

if col_family:
    family_values = (
        df[col_family].astype(str).str.upper()
        .str.replace(r"\s+", " ", regex=True).str.strip()
    )
    df["FamilySizeNum"] = family_values.map(family_map).astype(float)

income_map = {
    "5000": 5000,
    "5,000": 5000,
    "5,000-10,000": 7500,
    "10,000-15,000": 12500,
    "15,000,20,000": 17500,
    "15,000-20,000": 17500,
    "20,000-30,000": 25000,
    "ABOVE 30,000": 35000,
    "ABOVE30,000": 35000,
}

if col_income:
    income_values = (
        df[col_income].astype(str).str.upper()
        .str.replace(r"\s+", "", regex=True)
        .str.replace("–", "-", regex=False)
    )
    df["IncomeNum"] = income_values.map(income_map).astype(float)


tabs = st.tabs([
    "Consumption Profile",
    "Clustering (K-Means)",
    "Classification (Decision Tree)",
    "Association Rules (Apriori)",
    "Conservation & Usage Patterns",
    "Data-Driven Recommendations",
])


with tabs[0]:
    st.subheader("Household Consumption Profile")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Households", len(df))

    if "DailyLiters" in df:
        c2.metric("Mean Daily Use", f"{df['DailyLiters'].mean():.1f} L")
        c3.metric("Median Daily Use", f"{df['DailyLiters'].median():.1f} L")

    if "MonthlyBill" in df:
        c4.metric(
            "Mean Monthly Bill",
            f"₱ {df['MonthlyBill'].mean():.0f}"
        )

    st.markdown("---")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### Consumption Level Distribution")

        if (
            "ConsumptionLevel" in df
            and df["ConsumptionLevel"].notna().any()
        ):
            items = safe_value_counts(df, "ConsumptionLevel")

            items = (
                items.set_index("Label")
                .reindex(["Low", "Medium", "High"])
                .fillna(0)
                .reset_index()
            )

            render_svg_table(items, "Label", "Count", "#D97736", title="Counts by Level")

    with col_b:
        st.markdown("### Households by Water Source")

        if col_source:
            items = safe_value_counts(df, col_source)
            render_svg_table(items, "Label", "Count", "#4A7C59", title="Households per Source")

    st.markdown("---")

    col_c, col_d = st.columns(2)

    with col_c:
        st.markdown("### Mean Daily Use by Family Size")

        if (
            "FamilySizeNum" in df
            and df["FamilySizeNum"].notna().any()
            and "DailyLiters" in df
        ):
            grp = (
                df.dropna(subset=["FamilySizeNum", "DailyLiters"])
                .groupby("FamilySizeNum")["DailyLiters"]
                .mean()
                .reset_index()
            )

            grp["Label"] = grp["FamilySizeNum"].astype(str) + " Persons"

            render_svg_table(
                grp[["Label", "DailyLiters"]],
                "Label",
                "DailyLiters",
                "#2D4A3E",
                title="Avg Liters by Family Size"
            )

    with col_d:
        st.markdown("### Mean Daily Use by Income Band")

        if (
            "IncomeNum" in df
            and df["IncomeNum"].notna().any()
            and "DailyLiters" in df
        ):
            gi = (
                df.dropna(subset=["IncomeNum", "DailyLiters"])
                .groupby("IncomeNum")["DailyLiters"]
                .mean()
                .reset_index()
            )

            gi["Label"] = "₱ " + gi["IncomeNum"].astype(int).astype(str)

            render_svg_table(
                gi[["Label", "DailyLiters"]],
                "Label",
                "DailyLiters",
                "#7A9E7E",
                title="Avg Liters by Income"
            )


with tabs[1]:
    st.subheader("K-Means Clustering Analysis")

    feature_cols = [
        c for c in [
            "FamilySizeNum",
            "IncomeNum",
            "DailyLiters",
            "MonthlyBill",
        ]
        if c in df and df[c].notna().any()
    ]

    cluster_ready = (
        df.dropna(subset=feature_cols).copy()
        if feature_cols
        else pd.DataFrame()
    )

    if len(cluster_ready) >= 8 and len(feature_cols) >= 2:
        X = cluster_ready[feature_cols].to_numpy(dtype=np.float64)
        Xs = StandardScaler().fit_transform(X)

        max_k = min(6, len(cluster_ready) - 1)
        ks = list(range(2, max_k + 1))

        wcss, sil, dbi = [], [], []

        for k in ks:
            km = KMeans(
                n_clusters=k,
                n_init=10,
                random_state=42,
            ).fit(Xs)

            wcss.append(km.inertia_)
            sil.append(silhouette_score(Xs, km.labels_))
            dbi.append(davies_bouldin_score(Xs, km.labels_))

        metrics_df = pd.DataFrame({
            "k": ks,
            "WCSS": wcss,
            "Silhouette": sil,
            "DaviesBouldin": dbi,
        })

        c1, c2 = st.columns(2)

        with c1:
            st.markdown("### Elbow Method (WCSS)")

            m_df = metrics_df.copy()
            m_df["Label"] = "k=" + m_df["k"].astype(str)

            render_svg_table(
                m_df[["Label", "WCSS"]],
                "Label",
                "WCSS",
                "#D97736",
                title="WCSS per Cluster Count"
            )

            st.dataframe(
                metrics_df.set_index("k"),
                use_container_width=True,
            )

        with c2:
            st.markdown("### Silhouette Score")

            m_df = metrics_df.copy()
            m_df["Label"] = "k=" + m_df["k"].astype(str)

            render_svg_table(
                m_df[["Label", "Silhouette"]],
                "Label",
                "Silhouette",
                "#2D4A3E",
                title="Silhouette Score per Cluster Count"
            )

        best_k = ks[int(np.argmax(sil))]

        st.info(
            f"Optimal K selected by maximum Silhouette Score: "
            f"**{best_k} clusters** "
            f"(Davies-Bouldin: {dbi[ks.index(best_k)]:.3f})"
        )

        km = KMeans(
            n_clusters=best_k,
            n_init=10,
            random_state=42,
        ).fit(Xs)

        cluster_ready["Cluster"] = km.labels_

        prof = cluster_ready.groupby("Cluster")[feature_cols].mean().round(2)
        prof["Households"] = cluster_ready.groupby("Cluster").size()

        st.markdown("### Cluster Profiles (Means)")
        st.dataframe(prof, use_container_width=True)

    else:
        st.warning(
            "Not enough complete household records or numeric features "
            "to perform K-Means clustering."
        )


with tabs[2]:
    st.subheader("Decision Tree Classification")

    if (
        "ConsumptionLevel" in df
        and df["ConsumptionLevel"].notna().sum() >= 12
    ):
        feat = [
            c for c in [
                "FamilySizeNum",
                "IncomeNum",
                "MonthlyBill",
            ]
            if c in df and df[c].notna().any()
        ]

        tree_df = df.dropna(
            subset=feat + ["ConsumptionLevel"]
        ).copy()

        if len(tree_df) >= 12 and feat:
            X = tree_df[feat].to_numpy(dtype=np.float64)
            y = tree_df["ConsumptionLevel"].to_numpy(dtype=str)

            try:
                Xtr, Xte, ytr, yte = train_test_split(
                    X,
                    y,
                    test_size=0.2,
                    random_state=42,
                    stratify=y,
                )

                clf = DecisionTreeClassifier(
                    max_depth=4,
                    random_state=42,
                )

                clf.fit(Xtr, ytr)
                pred = clf.predict(Xte)

                acc = accuracy_score(yte, pred)

                p, r, f1, _ = precision_recall_fscore_support(
                    yte,
                    pred,
                    average="macro",
                    zero_division=0,
                )

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("Accuracy", f"{acc:.3f}")
                c2.metric("Precision", f"{p:.3f}")
                c3.metric("Recall", f"{r:.3f}")
                c4.metric("F1-Score", f"{f1:.3f}")

                st.markdown("---")

                col_cm, col_tree = st.columns([1, 1.7])

                with col_cm:
                    st.markdown("### Confusion Matrix")

                    labels = sorted(set(yte) | set(pred))

                    cm = confusion_matrix(
                        yte,
                        pred,
                        labels=labels,
                    )

                    cm_df = pd.DataFrame(
                        cm,
                        index=[f"Actual {label}" for label in labels],
                        columns=[f"Pred {label}" for label in labels],
                    )

                    st.dataframe(
                        cm_df.style
                        .background_gradient(cmap="Oranges", axis=None)
                        .format("{:,}"),
                        use_container_width=True,
                    )

                with col_tree:
                    st.markdown("### Decision Tree Visualization")

                    fig, ax = plt.subplots(figsize=(20, 11))

                    plot_tree(
                        clf,
                        feature_names=feat,
                        class_names=[str(x) for x in clf.classes_],
                        filled=True,
                        rounded=True,
                        proportion=False,
                        impurity=True,
                        precision=2,
                        fontsize=9,
                        ax=ax,
                    )

                    ax.set_title(
                        "Household Water Consumption Classification",
                        fontsize=15,
                        fontweight="bold",
                        pad=20,
                    )

                    fig.tight_layout()

                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

            except ValueError as e:
                st.warning(
                    "The Decision Tree could not be trained with the "
                    f"current data split: {e}"
                )

        else:
            st.warning(
                "Not enough complete records or usable features "
                "for Decision Tree classification."
            )

    else:
        st.warning(
            "At least 12 valid consumption-level records are needed "
            "for Decision Tree classification."
        )


with tabs[3]:
    st.subheader("Apriori Association Rules")

    try:
        from mlxtend.frequent_patterns import apriori, association_rules

        arm_cols = []

        if col_family:
            arm_cols.append(col_family)

        if col_income:
            arm_cols.append(col_income)

        if col_source:
            arm_cols.append(col_source)

        if (
            "ConsumptionLevel" in df
            and df["ConsumptionLevel"].notna().any()
        ):
            arm_cols.append("ConsumptionLevel")

        arm_df = df[arm_cols].dropna().copy()

        if len(arm_df) >= 10 and len(arm_cols) >= 2:
            trans = pd.get_dummies(arm_df.astype(str))

            trans = trans.loc[
                :,
                trans.sum() / len(trans) >= 0.10
            ]

            if trans.shape[1] >= 3:
                freq = apriori(
                    trans,
                    min_support=0.10,
                    use_colnames=True,
                )

                if len(freq) > 0:
                    rules = association_rules(
                        freq,
                        metric="confidence",
                        min_threshold=0.60,
                    )

                    rules = (
                        rules[rules["lift"] > 1.0]
                        .drop_duplicates(subset=["antecedents", "consequents"])
                        .sort_values("lift", ascending=False)
                    )

                    if len(rules) > 0:
                        show = rules[
                            [
                                "antecedents",
                                "consequents",
                                "support",
                                "confidence",
                                "lift",
                            ]
                        ].copy()

                        show["antecedents"] = show[
                            "antecedents"
                        ].apply(lambda s: ", ".join(sorted(s)))

                        show["consequents"] = show[
                            "consequents"
                        ].apply(lambda s: ", ".join(sorted(s)))

                        st.markdown(
                            "### Discovered Association Patterns"
                        )
                        st.caption(
                            "Each item below is written as a sentence rather than a table. "
                            "Support shows how common the pattern is, confidence shows how often "
                            "the outcome occurs with the condition, and lift compares it with "
                            "the outcome's overall frequency."
                        )

                        top = show.head(10).copy()
                        chart_rules = top.copy()
                        chart_rules["Rule"] = (
                            chart_rules["antecedents"]
                            + "  →  "
                            + chart_rules["consequents"]
                        )

                        fig, ax = plt.subplots(
                            figsize=(11, max(4, 0.62 * len(chart_rules) + 1.5))
                        )
                        bars = ax.barh(
                            chart_rules["Rule"].iloc[::-1],
                            chart_rules["lift"].iloc[::-1],
                            color="#4A7C59",
                            edgecolor="white",
                            height=0.68,
                        )
                        ax.axvline(1.0, color="#D97736", linestyle="--",
                                   linewidth=1.5, label="Lift = 1 (no association)")
                        ax.set_xlabel("Lift (higher values indicate a stronger positive association)")
                        ax.set_title("Top Association Rules by Lift",
                                     loc="left", fontsize=13, fontweight="bold")
                        ax.grid(axis="x", linestyle="--", alpha=0.25)
                        ax.set_axisbelow(True)
                        ax.spines[["top", "right", "left"]].set_visible(False)
                        ax.tick_params(axis="y", labelsize=8, length=0)
                        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
                        ax.legend(frameon=False, loc="lower right")
                        ax.margins(x=0.18)
                        fig.tight_layout()
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)

                        st.markdown("### What the rules mean")
                        for rank, (_, rule) in enumerate(top.iterrows(), start=1):
                            antecedent = str(rule["antecedents"])
                            consequent = str(rule["consequents"])
                            support_pct = float(rule["support"]) * 100
                            confidence_pct = float(rule["confidence"]) * 100
                            lift_value = float(rule["lift"])
                            st.markdown(
                                f"**Pattern {rank}.** When **{antecedent}** is present, "
                                f"**{consequent}** is also observed. "
                                f"This pattern appears in **{support_pct:.1f}%** of records, "
                                f"has **{confidence_pct:.1f}% confidence**, and a "
                                f"**{lift_value:.2f} lift**."
                            )

                    else:
                        st.info(
                            "No association rules met the selected "
                            "confidence and lift thresholds."
                        )

                else:
                    st.info("No frequent itemsets were found.")

            else:
                st.info(
                    "Not enough frequent categories for association rules."
                )

        else:
            st.info(
                "At least 10 complete records and 2 usable variables "
                "are needed for Apriori analysis."
            )

    except ImportError:
        st.error(
            "The association rule library is unavailable. "
            "Install it using: pip install mlxtend"
        )


with tabs[4]:
    st.subheader("Conservation & Usage Patterns")

    act_present = [
        c for c in df.columns
        if any(act in c.upper() for act in activity_cols)
    ]

    activity_panel, most_activity_panel = st.columns(2)

    with activity_panel:
        if act_present:
            st.markdown("### Activity Frequency Profile")

            rows = []

            for c in act_present:
                label = next(
                    (
                        act_label
                        for act_key, act_label in activity_labels.items()
                        if act_key in c.upper()
                    ),
                    c,
                )

                for k, v in safe_value_counts(df, c).values.tolist():
                    frequency = str(k).strip().upper()
                    if frequency == "MOWNTHLY":
                        frequency = "MONTHLY"  # display-only spelling normalization
                    if frequency in [
                        "DAILY",
                        "WEEKLY",
                        "MONTHLY",
                        "RARELY",
                        "NEVER",
                    ]:
                        rows.append({
                            "Activity": label,
                            "Frequency": frequency,
                            "Households": v,
                        })

            af = pd.DataFrame(rows)

            if not af.empty:
                pivot = af.pivot_table(
                    index="Activity",
                    columns="Frequency",
                    values="Households",
                    aggfunc="sum",
                ).fillna(0)

                order = [
                    x for x in [
                        "DAILY",
                        "WEEKLY",
                        "MONTHLY",
                        "RARELY",
                        "NEVER",
                    ]
                    if x in pivot.columns
                ]

                pivot = pivot[order]

                fig, ax = plt.subplots(figsize=(10, 4.8))
                image = ax.imshow(pivot.values, aspect="auto", cmap="YlGn")
                ax.set_xticks(range(len(pivot.columns)), labels=pivot.columns)
                ax.set_yticks(range(len(pivot.index)), labels=pivot.index)
                ax.set_title("How Often Households Perform Each Activity",
                             loc="left", fontsize=13, fontweight="bold")
                ax.set_xlabel("Reported frequency")
                ax.tick_params(axis="both", labelsize=9)
                for i in range(pivot.shape[0]):
                    for j in range(pivot.shape[1]):
                        ax.text(j, i, f"{int(pivot.iloc[i, j])}",
                                ha="center", va="center", fontsize=9)
                fig.colorbar(image, ax=ax, label="Number of households")
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

                flat_counts = []

                for activity in pivot.index:
                    for freq in order:
                        if pivot.loc[activity, freq] > 0:
                            flat_counts.append({
                                "Label": f"{activity} ({freq})",
                                "Count": pivot.loc[activity, freq],
                            })

                flat_df = pd.DataFrame(flat_counts)

                if not flat_df.empty:
                    render_svg_table(
                        flat_df,
                        "Label",
                        "Count",
                        "#D97736",
                        title="Frequency Breakdown by Activity"
                    )

        else:
            st.info("No activity frequency columns were detected.")

    with most_activity_panel:
        st.markdown("### Activity Consuming Most Water")

        if col_most_activity:
            items = safe_value_counts(
                df,
                col_most_activity,
            )

            if not items.empty:
                render_svg_table(
                    items,
                    "Label",
                    "Count",
                    "#D97736",
                    title="Most Water-Consuming Activities"
                )
            else:
                st.info(
                    "The activity consumption column was found, "
                    "but it contains no usable responses."
                )

        else:
            st.warning(
                "Could not identify the survey column for "
                "'Activity Consuming Most Water'. "
                "Check the exact wording of the column header "
                "in your uploaded dataset."
            )

    st.markdown("---")

    conservation_panel, practice_panel = st.columns(2)

    with conservation_panel:
        if col_conserve:
            st.markdown("### Conservation Practice Adoption")

            items = safe_value_counts(
                df,
                col_conserve,
            )

            if not items.empty:
                render_svg_table(
                    items,
                    "Label",
                    "Count",
                    "#2D4A3E",
                    title="Adoption of Conservation Practices"
                )

    with practice_panel:
        if col_practice:
            st.markdown("### Top Conservation Methods Applied")

            items = safe_value_counts(
                df,
                col_practice,
                limit=10,
            )

            if not items.empty:
                render_svg_table(
                    items,
                    "Label",
                    "Count",
                    "#7A9E7E",
                    title="Top 10 Conservation Methods"
                )

    if col_shortage and col_source:
        st.markdown("---")
        st.markdown("### Water Shortage Experience by Source")

        ct = pd.crosstab(
            df[col_source].astype(str),
            df[col_shortage].astype(str),
        )

        fig, ax = plt.subplots(figsize=(9, 4.2))
        image = ax.imshow(ct.values, aspect="auto", cmap="YlGn")
        ax.set_xticks(range(len(ct.columns)), labels=ct.columns)
        ax.set_yticks(range(len(ct.index)), labels=ct.index)
        ax.set_title("Reported Water Shortage Frequency by Water Source",
                     loc="left", fontsize=13, fontweight="bold")
        ax.set_xlabel("How often shortage is experienced")
        ax.set_ylabel("Primary water source")
        ax.tick_params(axis="both", labelsize=8)
        for i in range(ct.shape[0]):
            for j in range(ct.shape[1]):
                ax.text(j, i, f"{int(ct.iloc[i, j])}",
                        ha="center", va="center", fontsize=9)
        fig.colorbar(image, ax=ax, label="Number of households")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        flat_ct = []

        for source in ct.index:
            for resp in ct.columns:
                if ct.loc[source, resp] > 0:
                    flat_ct.append({
                        "Label": f"{source} ({resp})",
                        "Count": ct.loc[source, resp],
                    })

        if flat_ct:
            flat_ct_df = pd.DataFrame(flat_ct)

            render_svg_table(
                flat_ct_df,
                "Label",
                "Count",
                "#4A7C59",
                title="Shortage Experiences by Water Source"
            )

with tabs[5]:
    st.subheader("Data-Driven Household Water Management Recommendations")
    st.caption(
        "Recommendations below are generated from the currently uploaded household "
        "dataset and the patterns displayed in the dashboard. Counts and percentages "
        "are calculated from available responses; no missing results are assumed."
    )

    recommendations = []

    # Consumption distribution: focus intervention on the largest observed group.
    if "ConsumptionLevel" in df:
        level_counts = df["ConsumptionLevel"].dropna().value_counts()
        if not level_counts.empty:
            dominant_level = str(level_counts.idxmax())
            dominant_count = int(level_counts.max())
            valid_levels = int(level_counts.sum())
            share = dominant_count / valid_levels * 100
            if dominant_level == "High":
                recommendations.append((
                    "Prioritize high-consumption households",
                    f"The High consumption group is the largest category "
                    f"({dominant_count:,} of {valid_levels:,} classified households, "
                    f"or {share:.1f}%). Prioritize household-level water audits, "
                    "leak checks, and practical conservation coaching for this group. "
                    "Use the activity profile below to focus the coaching on the "
                    "activities respondents identify as water-intensive."
                ))
            elif dominant_level == "Medium":
                recommendations.append((
                    "Prevent medium consumption from increasing",
                    f"The Medium consumption group is the largest category "
                    f"({dominant_count:,} of {valid_levels:,} classified households, "
                    f"or {share:.1f}%). Introduce preventive conservation reminders "
                    "and monitor whether these households shift toward the Low or "
                    "High category in subsequent assessments."
                ))
            else:
                recommendations.append((
                    "Maintain and reinforce lower-use practices",
                    f"The Low consumption group is the largest category "
                    f"({dominant_count:,} of {valid_levels:,} classified households, "
                    f"or {share:.1f}%). Document the practices used by these "
                    "households and share practical examples with other households "
                    "while continuing to monitor consumption."
                ))

    # Family size comparison.
    if {"FamilySizeNum", "DailyLiters"}.issubset(df.columns):
        family_use = (
            df.dropna(subset=["FamilySizeNum", "DailyLiters"])
            .groupby("FamilySizeNum")
            .agg(mean_liters=("DailyLiters", "mean"), households=("DailyLiters", "size"))
            .sort_values("mean_liters", ascending=False)
        )
        if not family_use.empty:
            top_family = family_use.index[0]
            top_mean = float(family_use.iloc[0]["mean_liters"])
            top_n = int(family_use.iloc[0]["households"])
            family_label = f"{top_family:g} persons (group midpoint)"
            recommendations.append((
                "Tailor conservation guidance to household size",
                f"The highest observed mean daily use is in the {family_label} "
                f"household-size category ({top_mean:.1f} liters per household per "
                f"day; {top_n:,} complete records). Provide guidance that accounts "
                "for the number of household members, and compare per-person use "
                "before concluding that larger households are less efficient."
            ))

    # Most water-consuming activity, based on the respondents' direct selection.
    if col_most_activity:
        activity_counts = safe_value_counts(df, col_most_activity)
        if not activity_counts.empty:
            activity = str(activity_counts.iloc[0]["Label"])
            count = int(activity_counts.iloc[0]["Count"])
            total = int(activity_counts["Count"].sum())
            recommendations.append((
                "Target the activity most often identified as water-intensive",
                f"'{activity}' received the highest number of selections "
                f"({count:,} of {total:,} valid responses, or "
                f"{count / total * 100:.1f}%). Direct conservation demonstrations "
                f"and information materials toward reducing water use during "
                f"{activity.lower()}, then reassess the activity profile."
            ))

    # Water source and shortage reports.
    if col_source and col_shortage:
        shortage_data = df[[col_source, col_shortage]].dropna().copy()
        if not shortage_data.empty:
            shortage_data[col_shortage] = shortage_data[col_shortage].astype(str).str.strip()
            shortage_data[col_source] = shortage_data[col_source].astype(str).str.strip()
            shortage_terms = ("often", "frequently", "always", "regularly")
            shortage_mask = shortage_data[col_shortage].str.lower().apply(
                lambda value: any(term in value for term in shortage_terms)
            )
            if shortage_mask.any():
                shortage_by_source = (
                    shortage_data.loc[shortage_mask, col_source]
                    .value_counts()
                )
                source = str(shortage_by_source.index[0])
                count = int(shortage_by_source.iloc[0])
                recommendations.append((
                    "Investigate water-source reliability",
                    f"Among responses whose wording indicates recurring shortage, "
                    f"'{source}' has the largest number of reports ({count:,}). "
                    "Coordinate a source-specific inspection and verify supply "
                    "continuity with the affected households before prioritizing "
                    "infrastructure or scheduling interventions."
                ))
            else:
                common_shortage = shortage_data[col_shortage].value_counts()
                response = str(common_shortage.index[0])
                count = int(common_shortage.iloc[0])
                recommendations.append((
                    "Monitor reported water availability",
                    f"The most common shortage response is '{response}' "
                    f"({count:,} valid responses). Review the full source-by-shortage "
                    "cross-tabulation and conduct periodic follow-up to identify "
                    "whether any water source requires intervention."
                ))

    # Conservation practice adoption and the most reported method.
    if col_conserve:
        conserve_counts = safe_value_counts(df, col_conserve)
        if not conserve_counts.empty:
            top_response = str(conserve_counts.iloc[0]["Label"])
            top_count = int(conserve_counts.iloc[0]["Count"])
            total = int(conserve_counts["Count"].sum())
            response_lower = top_response.lower()
            if any(term in response_lower for term in ("no", "never", "not practice", "none")):
                action = (
                    "Strengthen household awareness and practical demonstrations, "
                    "then identify barriers that prevent households from adopting "
                    "water-conservation practices."
                )
            else:
                action = (
                    "Reinforce existing conservation behavior and identify which "
                    "practices can be expanded to households reporting limited or "
                    "no adoption."
                )
            recommendations.append((
                "Improve conservation-practice adoption",
                f"The most frequent response to the conservation-practice question "
                f"is '{top_response}' ({top_count:,} of {total:,} valid responses, "
                f"or {top_count / total * 100:.1f}%). {action}"
            ))

    if col_practice:
        method_counts = safe_value_counts(df, col_practice, limit=1)
        if not method_counts.empty:
            method = str(method_counts.iloc[0]["Label"])
            count = int(method_counts.iloc[0]["Count"])
            recommendations.append((
                "Build on the most commonly reported conservation method",
                f"'{method}' is the most frequently reported method "
                f"({count:,} responses). Use it as an entry point for community "
                "information activities, while also promoting other feasible "
                "methods shown in the dashboard's conservation-method profile."
            ))

    if recommendations:
        for index, (heading, detail) in enumerate(recommendations, start=1):
            st.markdown(f"#### {index}. {heading}")
            st.write(detail)
            if index != len(recommendations):
                st.markdown("---")
        st.info(
            "Implementation note: Treat these findings as priorities for follow-up, "
            "not proof of cause and effect. Validate proposed actions with household "
            "consultations and monitor the same indicators over time."
        )
    else:
        st.warning(
            "The uploaded dataset does not contain enough recognized results to "
            "generate recommendations. Check that the consumption, activity, "
            "conservation, and water-shortage questionnaire columns are included."
        )

