import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==========================================
# TASK 5 - EXPLORATORY DATA ANALYSIS
# ==========================================

print("=" * 60)
print("TASK 5 - THE DISCOVERY PHASE (EDA)")
print("=" * 60)

# Create output folder
os.makedirs("outputs", exist_ok=True)

# ==========================================
# 1. LOAD DATA
# ==========================================

df = pd.read_csv("data/customer_eda.csv")

print("\n1. DATA LOADED")
print("Shape:", df.shape)

# ==========================================
# 2. BASIC DATA INSPECTION
# ==========================================

print("\n2. COLUMNS")
print(df.columns.tolist())

print("\nFIRST 5 ROWS")
print(df.head())

print("\nDATA TYPES")
print(df.dtypes)

print("\nDESCRIPTIVE STATISTICS")
print(df.describe(include="all").T)

# ==========================================
# 3. MISSING VALUES
# ==========================================

print("\n3. MISSING VALUE ANALYSIS")

missing = df.isnull().sum()

print(missing)

missing_report = pd.DataFrame({
    "Column": missing.index,
    "Missing_Count": missing.values
})

missing_report["Missing_Percentage"] = (
    missing_report["Missing_Count"]
    / len(df) * 100
).round(2)

missing_report.to_csv(
    "outputs/missing_value_report.csv",
    index=False
)

# ==========================================
# 4. DUPLICATES
# ==========================================

print("\n4. DUPLICATE ANALYSIS")

duplicates = df.duplicated().sum()

print("Duplicate Rows:", duplicates)

# ==========================================
# 5. NUMERIC SUMMARY
# ==========================================

print("\n5. NUMERIC SUMMARY")

numeric_columns = [
    "Age",
    "Monthly_Spend",
    "Sessions",
    "Satisfaction"
]

numeric_summary = df[numeric_columns].describe().T

numeric_summary["Median"] = (
    df[numeric_columns].median()
)

numeric_summary["Missing"] = (
    df[numeric_columns].isnull().sum()
)

print(numeric_summary)

numeric_summary.to_csv(
    "outputs/numeric_summary.csv"
)

# ==========================================
# 6. CHART 1
# MONTHLY SPEND DISTRIBUTION
# ==========================================

print("\n6. Creating Chart 1...")

plt.figure(figsize=(8, 5))

sns.histplot(
    df["Monthly_Spend"].dropna(),
    bins=30,
    kde=True
)

plt.title("Monthly Spend Distribution")
plt.xlabel("Monthly Spend")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(
    "outputs/01_monthly_spend_distribution.png"
)

plt.close()

# ==========================================
# 7. CHART 2
# PLAN COMPARISON
# ==========================================

print("Creating Chart 2...")

plan_analysis = (
    df.groupby("Plan")["Monthly_Spend"]
    .mean()
    .reset_index()
)

print("\nAverage Spend by Plan:")
print(plan_analysis)

plt.figure(figsize=(8, 5))

sns.barplot(
    data=plan_analysis,
    x="Plan",
    y="Monthly_Spend"
)

plt.title("Average Monthly Spend by Plan")
plt.xlabel("Plan")
plt.ylabel("Average Monthly Spend")

plt.tight_layout()

plt.savefig(
    "outputs/02_average_spend_by_plan.png"
)

plt.close()

# ==========================================
# 8. CHART 3
# SESSIONS VS SPEND
# ==========================================

print("Creating Chart 3...")

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Sessions",
    y="Monthly_Spend",
    hue="Plan",
    alpha=0.7
)

plt.title("Sessions vs Monthly Spend")
plt.xlabel("Sessions")
plt.ylabel("Monthly Spend")

plt.tight_layout()

plt.savefig(
    "outputs/03_sessions_vs_spend.png"
)

plt.close()

# ==========================================
# 9. CHART 4
# CONVERSION BY PLAN
# ==========================================

print("Creating Chart 4...")

conversion = pd.crosstab(
    df["Plan"],
    df["Conversion"],
    normalize="index"
) * 100

print("\nConversion Percentage by Plan:")
print(conversion)

conversion.plot(
    kind="bar",
    stacked=True,
    figsize=(8, 5)
)

plt.title("Conversion Rate by Plan")
plt.xlabel("Plan")
plt.ylabel("Percentage")

plt.tight_layout()

plt.savefig(
    "outputs/04_conversion_by_plan.png"
)

plt.close()

# ==========================================
# 10. CORRELATION ANALYSIS
# ==========================================

print("Creating Correlation Chart...")

correlation = df[
    numeric_columns
].corr()

print("\nCorrelation:")
print(correlation)

plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f"
)

plt.title("Correlation Matrix")

plt.tight_layout()

plt.savefig(
    "outputs/05_correlation_heatmap.png"
)

plt.close()

# ==========================================
# 11. OUTLIER ANALYSIS
# ==========================================

print("\n11. OUTLIER ANALYSIS")

Q1 = df["Monthly_Spend"].quantile(0.25)

Q3 = df["Monthly_Spend"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR

upper_limit = Q3 + 1.5 * IQR

outliers = df[
    (df["Monthly_Spend"] < lower_limit) |
    (df["Monthly_Spend"] > upper_limit)
]

print("Lower Limit:", round(lower_limit, 2))
print("Upper Limit:", round(upper_limit, 2))
print("Outlier Count:", len(outliers))

outliers.to_csv(
    "outputs/monthly_spend_outliers.csv",
    index=False
)

# ==========================================
# 12. COUNTRY ANALYSIS
# ==========================================

print("\n12. COUNTRY ANALYSIS")

country_analysis = (
    df.groupby("Country", dropna=False)
    .agg(
        Customers=("Customer_ID", "count"),
        Average_Spend=("Monthly_Spend", "mean"),
        Average_Sessions=("Sessions", "mean")
    )
    .reset_index()
)

print(country_analysis)

country_analysis.to_csv(
    "outputs/country_analysis.csv",
    index=False
)

# ==========================================
# 13. CANDIDATE INSIGHTS
# ==========================================

print("\n13. CANDIDATE INSIGHTS")

premium_spend = df[
    df["Plan"] == "Premium"
]["Monthly_Spend"].mean()

basic_spend = df[
    df["Plan"] == "Basic"
]["Monthly_Spend"].mean()

overall_conversion = (
    df["Conversion"]
    .eq("Yes")
    .mean() * 100
)

high_session_conversion = (
    df.loc[
        df["Sessions"] >= 18,
        "Conversion"
    ]
    .eq("Yes")
    .mean() * 100
)

insights = pd.DataFrame({

    "Insight": [

        "Average Premium monthly spend",

        "Average Basic monthly spend",

        "Overall conversion rate",

        "Conversion rate for customers with 18+ sessions",

        "Monthly spend IQR outliers"

    ],

    "Value": [

        round(premium_spend, 2),

        round(basic_spend, 2),

        round(overall_conversion, 2),

        round(high_session_conversion, 2),

        len(outliers)

    ]

})

print(insights)

insights.to_csv(
    "outputs/candidate_insights.csv",
    index=False
)

# ==========================================
# 14. FINAL SUMMARY
# ==========================================

final_summary = pd.DataFrame({

    "Metric": [

        "Total Records",

        "Total Columns",

        "Duplicate Rows",

        "Missing Cells",

        "Monthly Spend Outliers",

        "Overall Conversion Rate"

    ],

    "Value": [

        len(df),

        len(df.columns),

        duplicates,

        int(df.isnull().sum().sum()),

        len(outliers),

        round(overall_conversion, 2)

    ]

})

final_summary.to_csv(
    "outputs/EDA_summary_report.csv",
    index=False
)

# ==========================================
# FINAL MESSAGE
# ==========================================

print("\n" + "=" * 60)
print("TASK 5 COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nGenerated Charts:")

print("1. Monthly Spend Distribution")
print("2. Average Spend by Plan")
print("3. Sessions vs Monthly Spend")
print("4. Conversion Rate by Plan")
print("5. Correlation Matrix")

print("\nGenerated Reports:")

print("1. numeric_summary.csv")
print("2. missing_value_report.csv")
print("3. monthly_spend_outliers.csv")
print("4. country_analysis.csv")
print("5. candidate_insights.csv")
print("6. EDA_summary_report.csv")

print("\nAll EDA outputs generated successfully.")