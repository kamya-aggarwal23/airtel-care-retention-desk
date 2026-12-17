
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    """Bar chart showing mean resolution hours for four metro cities."""

    closed = tickets.dropna(subset=["resolution_hours"])

    city_means = (
        closed[closed["city"].isin(METRO_CITIES)]
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(METRO_CITIES)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    city_means.plot(kind="bar", ax=ax)

    ax.set_title("Mean resolution time by city (4 metro cities)")
    ax.set_xlabel("City")
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_ylim(bottom=0)
    ax.tick_params(axis="x", rotation=0)

    return fig


def chart_resolution_hist(tickets):
    """Histogram showing the distribution of closed-ticket resolution hours."""

    closed = tickets.dropna(subset=["resolution_hours"])

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(closed["resolution_hours"], bins=30)

    ax.set_title(
        f"Distribution of resolution hours (n={len(closed)})"
    )
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Number of tickets")

    return fig


def chart_corr_heatmap(features):
    """Heatmap showing correlations between numeric subscriber features."""

    numeric_features = features.select_dtypes(include="number")
    correlation = numeric_features.corr()

    fig, ax = plt.subplots(figsize=(12, 9))

    image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)

    ax.set_xticks(range(len(correlation.columns)))
    ax.set_yticks(range(len(correlation.columns)))

    ax.set_xticklabels(correlation.columns, rotation=90)
    ax.set_yticklabels(correlation.columns)

    ax.set_title(
    f"Subscriber feature correlation heatmap ({len(correlation.columns)} features)"
)

    fig.colorbar(image, ax=ax, label="Correlation")

    fig.tight_layout()

    return fig
