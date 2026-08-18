import pandas as pd
import numpy as np
import os

np.random.seed(42)

os.makedirs("data", exist_ok=True)

n = 500

df = pd.DataFrame({
    "Customer_ID": range(10001, 10001 + n),

    "Age": np.random.randint(18, 66, n),

    "Gender": np.random.choice(
        ["Male", "Female"], n
    ),

    "Country": np.random.choice(
        ["India", "USA", "UK", "Canada", "Australia"],
        n,
        p=[0.40, 0.22, 0.14, 0.12, 0.12]
    ),

    "Device": np.random.choice(
        ["Mobile", "Desktop", "Tablet"],
        n,
        p=[0.58, 0.30, 0.12]
    ),

    "Plan": np.random.choice(
        ["Basic", "Standard", "Premium"],
        n,
        p=[0.40, 0.38, 0.22]
    ),

    "Monthly_Spend": np.round(
        np.random.gamma(4, 15, n) + 10,
        2
    ),

    "Sessions": np.random.poisson(12, n) + 1,

    "Conversion": np.random.choice(
        ["Yes", "No"],
        n,
        p=[0.24, 0.76]
    ),

    "Satisfaction": np.clip(
        np.round(np.random.normal(3.7, 0.8, n), 1),
        1,
        5
    )
})

# Create realistic relationships
df["Monthly_Spend"] += np.where(
    df["Plan"] == "Standard", 10, 0
)

df["Monthly_Spend"] += np.where(
    df["Plan"] == "Premium", 30, 0
)

df["Sessions"] += np.where(
    df["Device"] == "Mobile", 2, 0
)

# Add missing values for EDA
df.loc[[12, 87, 201], "Age"] = np.nan

df.loc[[31, 144, 318], "Monthly_Spend"] = np.nan

df.loc[[55, 233], "Country"] = np.nan

# Add unusual values for outlier investigation
df.loc[[72, 411], "Monthly_Spend"] *= 5

# Save dataset
df.to_csv(
    "data/customer_eda.csv",
    index=False
)

print("======================================")
print("Task 5 Dataset Generated Successfully")
print("======================================")
print("Records :", len(df))
print("Columns :", len(df.columns))
print("File    : data/customer_eda.csv")

print("\nFirst 5 records:")
print(df.head())