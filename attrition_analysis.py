"""
IBM Employee Attrition Analysis
================================
Author: Shriya Gadichanda
Tools: Python, pandas, seaborn, matplotlib
Dataset: IBM HR Analytics Employee Attrition (Kaggle)

Analyzes attrition drivers across department, tenure, compensation,
overtime load, and job satisfaction. Outputs charts and a summary
of key findings framed as HR recommendations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

# ── SETUP ────────────────────────────────────────────────────
plt.style.use("seaborn-v0_8-whitegrid")
TEAL = "#0D6E6E"
NAVY = "#0F2240"
ACCENT = "#00B4A6"
MUTED = "#64748B"

COLORS = [TEAL, NAVY, ACCENT, "#C8830A", "#5A7A96"]

sns.set_palette(COLORS)


# ── 1. LOAD & CLEAN DATA ────────────────────────────────────
def load_data(path="data/WA_Fn-UseC_-HR-Employee-Attrition.csv"):
    df = pd.read_csv(path)

    # Drop constant / non-informative columns
    df.drop(columns=["EmployeeCount", "Over18", "StandardHours"], inplace=True)

    # Encode binary target
    df["AttritionBinary"] = (df["Attrition"] == "Yes").astype(int)

    # Create tenure bands
    bins = [0, 1, 3, 5, 10, 100]
    labels = ["0-1 yr", "1-3 yr", "3-5 yr", "5-10 yr", "10+ yr"]
    df["TenureBand"] = pd.cut(
        df["YearsAtCompany"], bins=bins, labels=labels, right=True
    )

    # Income bands
    df["IncomeBand"] = pd.cut(
        df["MonthlyIncome"],
        bins=4,
        labels=["Low", "Mid-Low", "Mid-High", "High"]
    )

    print(f"Dataset loaded: {df.shape[0]} employees, {df.shape[1]} features")
    print(f"Overall attrition rate: {df['AttritionBinary'].mean():.1%}\n")
    return df


# ── 2. SUMMARY STATS ────────────────────────────────────────
def print_summary(df):
    print("=" * 55)
    print("KEY ATTRITION STATISTICS")
    print("=" * 55)

    overall = df["AttritionBinary"].mean()
    print(f"Overall attrition rate:          {overall:.1%}")

    # By department
    print("\nAttrition by Department:")
    dept = (
        df.groupby("Department")["AttritionBinary"]
        .agg(["mean", "count", "sum"])
        .rename(columns={"mean": "rate", "count": "total", "sum": "left"})
    )
    dept["rate"] = dept["rate"].map("{:.1%}".format)
    print(dept.to_string())

    # Overtime
    ot = df.groupby("OverTime")["AttritionBinary"].mean()
    print(f"\nAttrition - Overtime Yes:  {ot['Yes']:.1%}")
    print(f"Attrition - Overtime No:   {ot['No']:.1%}")
    print(f"Overtime multiplier:       {ot['Yes']/ot['No']:.1f}x")

    # Tenure bands
    print("\nAttrition by Tenure Band:")
    tenure = df.groupby("TenureBand", observed=True)["AttritionBinary"].mean()
    for band, rate in tenure.items():
        print(f"  {band:<10} {rate:.1%}")

    first_yr = tenure.iloc[0]
    last_yr = tenure.iloc[-1]
    print(f"\nFirst-year vs. 10+ yr multiplier: {first_yr/last_yr:.1f}x")
    print("=" * 55)


# ── 3. VISUALIZATIONS ───────────────────────────────────────
def plot_attrition_by_department(df):
    fig, ax = plt.subplots(figsize=(8, 4))

    dept_rates = (
        df.groupby("Department")["AttritionBinary"]
        .mean()
        .sort_values(ascending=True) * 100
    )

    bars = ax.barh(dept_rates.index, dept_rates.values, color=TEAL, height=0.5)

    for bar, val in zip(bars, dept_rates.values):
        ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=11, color=NAVY)

    ax.set_xlabel("Attrition Rate (%)", color=MUTED)
    ax.set_title("Attrition Rate by Department", fontsize=14, fontweight="bold",
                 color=NAVY, pad=12)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=MUTED)
    plt.tight_layout()
    plt.savefig("output/01_attrition_by_department.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 01_attrition_by_department.png")


def plot_tenure_band(df):
    fig, ax = plt.subplots(figsize=(9, 4))

    tenure_rates = (
        df.groupby("TenureBand", observed=True)["AttritionBinary"]
        .mean() * 100
    )

    colors = [TEAL if v == tenure_rates.max() else "#C8D8E4"
              for v in tenure_rates.values]

    bars = ax.bar(tenure_rates.index, tenure_rates.values, color=colors, width=0.6)

    for bar, val in zip(bars, tenure_rates.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", fontsize=10, color=NAVY)

    ax.set_ylabel("Attrition Rate (%)", color=MUTED)
    ax.set_title("Attrition Rate by Tenure Band", fontsize=14, fontweight="bold",
                 color=NAVY, pad=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED)
    plt.tight_layout()
    plt.savefig("output/02_attrition_by_tenure.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 02_attrition_by_tenure.png")


def plot_overtime_impact(df):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    ot_rates = df.groupby("OverTime")["AttritionBinary"].mean() * 100

    # Bar chart
    axes[0].bar(["No Overtime", "Overtime"], ot_rates.values,
                color=["#C8D8E4", TEAL], width=0.5)
    for i, val in enumerate(ot_rates.values):
        axes[0].text(i, val + 0.5, f"{val:.1f}%", ha="center",
                     fontsize=12, color=NAVY, fontweight="bold")
    axes[0].set_ylabel("Attrition Rate (%)", color=MUTED)
    axes[0].set_title("Overtime vs. Attrition", fontsize=13, fontweight="bold",
                      color=NAVY)
    axes[0].spines[["top", "right"]].set_visible(False)

    # Crosstab heatmap by dept
    ct = df.pivot_table(
        index="Department", columns="OverTime",
        values="AttritionBinary", aggfunc="mean"
    ) * 100

    sns.heatmap(ct, ax=axes[1], cmap="Blues", annot=True, fmt=".1f",
                linewidths=0.5, cbar_kws={"label": "Attrition %"})
    axes[1].set_title("Attrition % by Dept & Overtime", fontsize=13,
                      fontweight="bold", color=NAVY)
    axes[1].set_xlabel("")

    plt.tight_layout()
    plt.savefig("output/03_overtime_impact.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 03_overtime_impact.png")


def plot_compensation_heatmap(df):
    fig, ax = plt.subplots(figsize=(9, 5))

    pivot = df.pivot_table(
        index="IncomeBand", columns="JobLevel",
        values="AttritionBinary", aggfunc="mean"
    ) * 100

    sns.heatmap(pivot, ax=ax, cmap="YlOrRd", annot=True, fmt=".1f",
                linewidths=0.5, cbar_kws={"label": "Attrition %"})

    ax.set_title("Attrition Rate by Income Band & Job Level",
                 fontsize=13, fontweight="bold", color=NAVY, pad=12)
    ax.set_xlabel("Job Level (1=Entry, 5=Director)", color=MUTED)
    ax.set_ylabel("Income Band", color=MUTED)

    plt.tight_layout()
    plt.savefig("output/04_compensation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 04_compensation_heatmap.png")


def plot_risk_matrix(df):
    """Segment employees by satisfaction + overtime into risk quadrants."""
    fig, ax = plt.subplots(figsize=(8, 6))

    df["SatisfactionGroup"] = df["JobSatisfaction"].apply(
        lambda x: "Low Satisfaction" if x <= 2 else "High Satisfaction"
    )

    risk = df.groupby(["SatisfactionGroup", "OverTime"])["AttritionBinary"] \
             .mean().reset_index() * 100
    risk.columns = ["Satisfaction", "OverTime", "AttritionRate"]
    risk["AttritionRate"] = (
        df.groupby(["SatisfactionGroup", "OverTime"])["AttritionBinary"]
        .mean().reset_index()["AttritionBinary"] * 100
    )

    pivot = risk.pivot(index="Satisfaction", columns="OverTime",
                       values="AttritionRate")

    sns.heatmap(pivot, ax=ax, cmap="RdYlGn_r", annot=True, fmt=".1f",
                linewidths=1, vmin=0, vmax=50,
                cbar_kws={"label": "Attrition %"})

    ax.set_title("Attrition Risk Matrix: Satisfaction vs. Overtime",
                 fontsize=13, fontweight="bold", color=NAVY, pad=12)
    ax.set_xlabel("Overtime", color=MUTED)
    ax.set_ylabel("Job Satisfaction", color=MUTED)

    plt.tight_layout()
    plt.savefig("output/05_risk_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 05_risk_matrix.png")


# ── 4. MAIN ──────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    os.makedirs("output", exist_ok=True)

    df = load_data()
    print_summary(df)

    print("\nGenerating visualizations...")
    plot_attrition_by_department(df)
    plot_tenure_band(df)
    plot_overtime_impact(df)
    plot_compensation_heatmap(df)
    plot_risk_matrix(df)

    print("\nAll charts saved to /output/")
    print("\nTop 3 HR Recommendations:")
    print("1. Launch structured 90-day onboarding program to address first-year attrition cliff")
    print("2. Audit overtime distribution — high-overtime roles show 3x attrition risk")
    print("3. Introduce mid-band compensation reviews for low-satisfaction employees in Sales")
