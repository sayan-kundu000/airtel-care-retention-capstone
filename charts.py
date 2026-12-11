"""Part C, Task 5: Chart-drawing functions returning matplotlib Figures (Agg backend, no files saved)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    """Return a Figure showing mean closed-ticket resolution hours for the four metro cities."""
    closed = tickets.dropna(subset=["resolution_hours"])
    metro_means = (
        closed[closed["city"].isin(METROS)]
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(METROS)
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(metro_means.index, metro_means.values, color=["#2b6cb0", "#3182ce", "#c53030", "#4299e1"])
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_xlabel("Metro City")
    slowest_city = metro_means.idxmax()
    fastest_city = metro_means.idxmin()
    ax.set_title(
        f"Mean Resolution Time Across 4 Metros: {slowest_city} ({metro_means.max():.1f}h) "
        f"vs {fastest_city} ({metro_means.min():.1f}h)"
    )
    return fig


def chart_resolution_hist(tickets):
    """Return a Figure showing the distribution of closed-ticket resolution hours."""
    vals = tickets["resolution_hours"].dropna()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(vals, bins=25, color="#3182ce", edgecolor="white")
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Ticket Count")
    ax.set_title(
        f"Resolution Hours Distribution Across {len(vals)} Closed Tickets "
        f"(Median {vals.median():.1f}h, Mean {vals.mean():.1f}h)"
    )
    return fig


def chart_corr_heatmap(features):
    """Return a Figure showing the correlation matrix of numeric subscriber features."""
    numeric_df = features.select_dtypes(include="number").fillna(0)
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title(f"Numeric Feature Correlation Matrix Across {len(features)} Subscribers")
    return fig
