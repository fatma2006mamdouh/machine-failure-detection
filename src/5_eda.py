import pandas as pd
import matplotlib.pyplot as plt
import os


from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = BASE_DIR / "Data" / "raw" / "ai4i2020.csv"
ANALYSIS_DIR = BASE_DIR / "Data" / "analysis"
PROCESSED_DIR = BASE_DIR / "Data" / "processed"

df = pd.read_csv(RAW_DATA_PATH)

ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

failure_counts = (
    df["Machine failure"]
    .value_counts()
    .reindex([0, 1], fill_value=0)
)

labels = ["No Failure", "Failure"]

plt.figure(figsize=(7, 5))

bars = plt.bar(labels, failure_counts.values)

plt.title("Machine Failure Distribution")
plt.xlabel("Machine Status")
plt.ylabel("Number of Records")

for bar, count in zip(bars, failure_counts.values):

    percentage = (count / len(df)) * 100

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{count}\n({percentage:.2f}%)",
        ha="center",
        va="bottom"
    )

plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

plt.savefig(
    ANALYSIS_DIR / "1_machine_failure_distribution.png",
    dpi=300
)

plt.show()

# ==========================================
# 2. MACHINE TYPE DISTRIBUTION
# ==========================================

type_counts = df["Type"].value_counts().reindex(
    ["L", "M", "H"],
    fill_value=0
)

plt.figure(figsize=(7, 5))

bars = plt.bar(type_counts.index, type_counts.values)

plt.title("Machine Type Distribution")
plt.xlabel("Machine Type")
plt.ylabel("Number of Records")

for bar, count in zip(bars, type_counts.values):

    percentage = (count / len(df)) * 100

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{count}\n({percentage:.2f}%)",
        ha="center",
        va="bottom"
    )

plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

plt.savefig(
    ANALYSIS_DIR / "02_machine_type_distribution.png",
    dpi=300
)

plt.show()

# ==========================================
# 3. FAILURE TYPES DISTRIBUTION
# ==========================================

failure_cols = ["TWF", "HDF", "PWF", "OSF", "RNF"]

failure_type_counts = df[failure_cols].sum().sort_values(
    ascending=False
)

plt.figure(figsize=(8, 5))

bars = plt.bar(
    failure_type_counts.index,
    failure_type_counts.values
)

plt.title("Failure Types Distribution")
plt.xlabel("Failure Type")
plt.ylabel("Number of Records")

for bar, count in zip(bars, failure_type_counts.values):

    percentage = (count / len(df)) * 100

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{count}\n({percentage:.2f}%)",
        ha="center",
        va="bottom"
    )

plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

plt.savefig(
    ANALYSIS_DIR / "03_failure_types_distribution.png",
    dpi=300
)

plt.show()

# ==========================================
# 4. NUMERICAL FEATURES DISTRIBUTIONS
# ==========================================

sensor_cols = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

for col in sensor_cols:

    plt.figure(figsize=(8, 5))

    plt.hist(
        df[col],
        bins=30,
        edgecolor="black",
        alpha=0.7
    )

    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")

    plt.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()

    filename = (
        col.replace(" ", "_")
        .replace("[", "")
        .replace("]", "")
        .replace("/", "_")
        .lower()
    )

    plt.savefig(
        ANALYSIS_DIR / f"04_{filename}_histogram.png",
        dpi=300
    )

    plt.show()
    plt.close()

# ==========================================
# 5. BOXPLOTS FOR NUMERICAL FEATURES
# ==========================================

for col in sensor_cols:

    plt.figure(figsize=(8, 4))

    plt.boxplot(
        df[col],
        vert=False
    )

    plt.title(f"Boxplot of {col}")
    plt.xlabel(col)

    plt.grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()

    filename = (
        col.replace(" ", "_")
        .replace("[", "")
        .replace("]", "")
        .replace("/", "_")
        .lower()
    )

    plt.savefig(
        ANALYSIS_DIR / f"05_{filename}_boxplot.png",
        dpi=300
    )

    plt.show()
    plt.close()

# ==========================================
# 6. CORRELATION ANALYSIS
# ==========================================

correlation_cols = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

correlation_matrix = df[correlation_cols].corr(method="pearson")

print("\nCorrelation Matrix:")
print(correlation_matrix.round(3))

plt.figure(figsize=(9, 7))

image = plt.imshow(
    correlation_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.xticks(
    range(len(correlation_cols)),
    correlation_cols,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(correlation_cols)),
    correlation_cols
)

for i in range(len(correlation_cols)):
    for j in range(len(correlation_cols)):

        plt.text(
            j,
            i,
            f"{correlation_matrix.iloc[i, j]:.2f}",
            ha="center",
            va="center"
        )

plt.title("Correlation Heatmap of Sensor Features")

plt.colorbar(image, label="Pearson Correlation")

plt.tight_layout()

plt.savefig(
    ANALYSIS_DIR / "06_correlation_heatmap.png",
    dpi=300
)

plt.show()
plt.close()

# ==========================================
# 7. SCATTER PLOTS - FEATURE RELATIONSHIPS
# ==========================================

feature_pairs = [
    (
        "Air temperature [K]",
        "Process temperature [K]"
    ),
    (
        "Rotational speed [rpm]",
        "Torque [Nm]"
    )
]

for x_col, y_col in feature_pairs:

    plt.figure(figsize=(8, 5))

    plt.scatter(
        df[x_col],
        df[y_col],
        alpha=0.4,
        s=15
    )

    plt.title(f"{x_col} vs {y_col}")
    plt.xlabel(x_col)
    plt.ylabel(y_col)

    plt.grid(linestyle="--", alpha=0.4)

    plt.tight_layout()

    filename = (
        f"{x_col.split(' [')[0]}_vs_{y_col.split(' [')[0]}"
        .replace(" ", "_")
        .lower()
    )

    plt.savefig(
        ANALYSIS_DIR / f"07_{filename}_scatter.png",
        dpi=300
    )

    plt.show()
    plt.close()

# ==========================================
# 8. FEATURES VS MACHINE FAILURE
# ==========================================

no_failure = df[df["Machine failure"] == 0]
failure = df[df["Machine failure"] == 1]

for col in sensor_cols:

    plt.figure(figsize=(8, 5))

    plt.boxplot(
        [
            no_failure[col],
            failure[col]
        ],
        tick_labels=["No Failure", "Failure"]
    )

    plt.title(f"{col} vs Machine Failure")
    plt.xlabel("Machine Status")
    plt.ylabel(col)

    plt.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()

    filename = (
        col.replace(" ", "_")
        .replace("[", "")
        .replace("]", "")
        .replace("/", "_")
        .lower()
    )

    plt.savefig(
        ANALYSIS_DIR / f"08_{filename}_vs_failure.png",
        dpi=300
    )

    plt.show()
    plt.close()

# ==========================================
# 9. GROUPBY ANALYSIS - FEATURES VS FAILURE
# ==========================================

print("\n" + "=" * 60)
print("GROUPBY ANALYSIS: SENSOR FEATURES VS MACHINE FAILURE")
print("=" * 60)

groupby_summary = df.groupby("Machine failure")[sensor_cols].agg(
    ["mean", "median", "std"]
)

print("\nSensor Statistics by Machine Failure:")
print(groupby_summary.round(2).to_string())

# ==========================================
# 10. FAILURE RATE BY MACHINE TYPE
# ==========================================

print("\n" + "=" * 60)
print("FAILURE ANALYSIS BY MACHINE TYPE")
print("=" * 60)

type_summary = df.groupby("Type").agg(
    total_machines=("Machine failure", "count"),
    failure_count=("Machine failure", "sum")
)

type_summary["failure_rate"] = (
    type_summary["failure_count"] /
    type_summary["total_machines"] * 100
)

print("\nFailure Statistics by Machine Type:")
print(type_summary.round(2).to_string())

# ==========================================
# 11. FAILURE RATE BY MACHINE TYPE PLOT
# ==========================================

plt.figure(figsize=(8, 5))

bars = plt.bar(
    type_summary.index,
    type_summary["failure_rate"]
)

plt.title("Failure Rate by Machine Type")
plt.xlabel("Machine Type")
plt.ylabel("Failure Rate (%)")

for bar, rate in zip(bars, type_summary["failure_rate"]):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{rate:.2f}%",
        ha="center",
        va="bottom"
    )

plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

plt.savefig(
    ANALYSIS_DIR / "11_failure_rate_by_machine_type.png",
    dpi=300
)

plt.show()
plt.close()

# ==========================================
# 12. MULTICOLLINEARITY CHECK USING VIF
# ==========================================

from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

print("\n" + "=" * 60)
print("MULTICOLLINEARITY ANALYSIS USING VIF")
print("=" * 60)

X_vif = df[sensor_cols].copy()

X_vif = add_constant(X_vif)

vif_data = pd.DataFrame()

vif_data["Feature"] = sensor_cols

vif_data["VIF"] = [
    variance_inflation_factor(X_vif.values, i)
    for i in range(1, X_vif.shape[1])
]

print("\nVIF Results:")
print(vif_data.round(2).to_string(index=False))

# ==========================================
# 13. RARE CATEGORIES ANALYSIS
# ==========================================

print("\n" + "=" * 60)
print("RARE CATEGORIES ANALYSIS")
print("=" * 60)

type_counts = df["Type"].value_counts()

type_percentages = (
    df["Type"].value_counts(normalize=True) * 100
)

type_summary = pd.DataFrame({
    "Count": type_counts,
    "Percentage": type_percentages
})

print("\nMachine Type Distribution:")
print(type_summary.round(2).to_string())

rare_threshold = 5

rare_categories = type_summary[
    type_summary["Percentage"] < rare_threshold
]

print("\nRare Machine Types (below 5%):")

if rare_categories.empty:
    print("No rare machine types found.")
else:
    print(rare_categories.round(2).to_string())


# ==========================================
# 14. RARE FAILURE TYPES ANALYSIS
# ==========================================

print("\n" + "=" * 60)
print("RARE FAILURE TYPES ANALYSIS")
print("=" * 60)

failure_type_counts = df[failure_cols].sum()

failure_type_percentages = (
    df[failure_cols].mean() * 100
)

failure_type_summary = pd.DataFrame({
    "Count": failure_type_counts,
    "Percentage": failure_type_percentages
})

print("\nFailure Type Distribution:")
print(
    failure_type_summary
    .sort_values("Count", ascending=False)
    .round(2)
    .to_string()
)

# ==========================================
# 15. IDENTIFY RARE FAILURE TYPES
# ==========================================

print("\n" + "=" * 60)
print("IDENTIFYING RARE FAILURE TYPES")
print("=" * 60)

rare_threshold = 1.0

rare_failure_types = failure_type_summary[
    failure_type_summary["Percentage"] < rare_threshold
]

print("\nRare Failure Types (below 1%):")

if len(rare_failure_types) > 0:
    print(rare_failure_types.round(2).to_string())
else:
    print("No rare failure types found.")

# ==========================================
# 16. EDA INSIGHTS & FINDINGS
# ==========================================

print("\n" + "=" * 60)
print("EDA INSIGHTS & FINDINGS")
print("=" * 60)

failure_rate = df["Machine failure"].mean() * 100
no_failure_rate = 100 - failure_rate

print("\nFinding 1: Machine Failure Imbalance")
print(f"Failure Rate: {failure_rate:.2f}%")
print(f"No Failure Rate: {no_failure_rate:.2f}%")

correlation = df[sensor_cols].corr()

air_process_corr = correlation.loc[
    "Air temperature [K]",
    "Process temperature [K]"
]

speed_torque_corr = correlation.loc[
    "Rotational speed [rpm]",
    "Torque [Nm]"
]

print("\nFinding 2: Strong Sensor Correlations")
print(f"Air Temperature vs Process Temperature: {air_process_corr:.3f}")
print(f"Rotational Speed vs Torque: {speed_torque_corr:.3f}")

type_failure_rate = (
    df.groupby("Type")["Machine failure"]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
)

print("\nFinding 3: Failure Rate by Machine Type")
print(type_failure_rate.round(2).to_string())

failure_type_percentages = df[failure_cols].mean() * 100

rare_types = failure_type_percentages[
    failure_type_percentages < 1
]

print("\nFinding 4: Rare Failure Types")
print(rare_types.round(2).to_string())
