"""
visualizations.py
=================
All chart and map rendering for the Island Hopper application.

Functions
---------
- plot_route_map        : Plotly globe map with route arcs
- plot_airport_types    : Matplotlib bar chart of airport types
- plot_airports_by_country : Top-N countries by airport count
- plot_continent_scatter : Seaborn scatter of lat/lon by continent
- plot_reachable_by_continent : Bar chart of reachable airports per continent
- plot_time_breakdown   : Pie chart of time components for a route
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for Streamlit
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List


# ------------------------------------------------------------------
# Colour palette
# ------------------------------------------------------------------
CONTINENT_COLORS = {
    "AF": "#F4A261",  # Africa — amber
    "AN": "#A8DADC",  # Antarctica — icy blue
    "AS": "#E76F51",  # Asia — terracotta
    "EU": "#457B9D",  # Europe — steel blue
    "NA": "#2A9D8F",  # North America — teal
    "OC": "#8338EC",  # Oceania — violet
    "SA": "#FB5607",  # South America — orange
}

ROUTE_COLOR = "#FFD166"
STOP_COLOR = "#EF476F"
ENDPOINT_COLOR = "#06D6A0"


# ------------------------------------------------------------------
# Globe / map
# ------------------------------------------------------------------

def plot_route_map(
    path: List[int],
    df: pd.DataFrame,
    title: str = "Flight Route",
) -> go.Figure:
    """
    Render an interactive Plotly geo map with the route drawn as great-circle arcs.

    Parameters
    ----------
    path : list[int]
        Sequence of airport row indices.
    df : pd.DataFrame
        Cleaned airports DataFrame.
    title : str
        Figure title.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    fig = go.Figure()

    # --- Draw great-circle arcs for each leg ---
    for i in range(len(path) - 1):
        a = df.iloc[path[i]]
        b = df.iloc[path[i + 1]]
        fig.add_trace(go.Scattergeo(
            lat=[a["latitude_deg"], None, b["latitude_deg"]],
            lon=[a["longitude_deg"], None, b["longitude_deg"]],
            mode="lines",
            line=dict(width=2, color=ROUTE_COLOR),
            name="Route" if i == 0 else None,
            showlegend=(i == 0),
        ))

    # --- Intermediate stops ---
    if len(path) > 2:
        mid_indices = path[1:-1]
        mid_df = df.iloc[mid_indices]
        fig.add_trace(go.Scattergeo(
            lat=mid_df["latitude_deg"].tolist(),
            lon=mid_df["longitude_deg"].tolist(),
            mode="markers+text",
            marker=dict(size=10, color=STOP_COLOR, symbol="circle"),
            text=mid_df.apply(
                lambda r: r.get("iata_code") or r["ident"], axis=1
            ).tolist(),
            textposition="top center",
            textfont=dict(size=9, color="white"),
            name="Stops",
        ))

    # --- Departure & arrival ---
    endpoints = df.iloc[[path[0], path[-1]]]
    labels = ["Departure", "Arrival"]
    fig.add_trace(go.Scattergeo(
        lat=endpoints["latitude_deg"].tolist(),
        lon=endpoints["longitude_deg"].tolist(),
        mode="markers+text",
        marker=dict(size=16, color=ENDPOINT_COLOR, symbol="star"),
        text=[
            f"🛫 {endpoints.iloc[0]['name']}",
            f"🛬 {endpoints.iloc[1]['name']}",
        ],
        textposition=["top right", "top left"],
        textfont=dict(size=11, color=ENDPOINT_COLOR),
        name="Endpoints",
    ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=20, color="white")),
        geo=dict(
            showland=True, landcolor="#1a1a2e",
            showocean=True, oceancolor="#0f3460",
            showlakes=True, lakecolor="#0f3460",
            showcountries=True, countrycolor="#444466",
            showcoastlines=True, coastlinecolor="#334466",
            bgcolor="#0d0d1a",
            projection_type="orthographic",
        ),
        paper_bgcolor="#0d0d1a",
        plot_bgcolor="#0d0d1a",
        font=dict(color="white"),
        legend=dict(
            bgcolor="rgba(20,20,40,0.8)",
            bordercolor="#444466",
            borderwidth=1,
        ),
        margin=dict(l=0, r=0, t=50, b=0),
        height=520,
    )
    return fig


# ------------------------------------------------------------------
# Data Explorer charts
# ------------------------------------------------------------------

def _apply_dark_style(ax: plt.Axes, fig: plt.Figure) -> None:
    """Apply a consistent dark theme to a matplotlib figure."""
    fig.patch.set_facecolor("#0d0d1a")
    ax.set_facecolor("#13132b")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334466")


def plot_airport_types(df: pd.DataFrame) -> plt.Figure:
    """
    Bar chart showing count of large vs medium airports in the dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned airports DataFrame.

    Returns
    -------
    matplotlib.figure.Figure
    """
    counts = df["type"].value_counts()
    labels = [t.replace("_", " ").title() for t in counts.index]
    colors = ["#06D6A0", "#118AB2"]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, counts.values, color=colors[:len(labels)], edgecolor="#0d0d1a", linewidth=1.5)
    ax.bar_label(bars, fmt="%d", color="white", fontsize=11, fontweight="bold")
    ax.set_title("Airport Types in Dataset", fontsize=14, fontweight="bold", pad=12)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_xlabel("Airport Type", fontsize=11)
    _apply_dark_style(ax, fig)
    fig.tight_layout()
    return fig


def plot_airports_by_country(df: pd.DataFrame, top_n: int = 20) -> plt.Figure:
    """
    Horizontal bar chart of the top N countries by airport count.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned airports DataFrame.
    top_n : int
        Number of countries to display (default 20).

    Returns
    -------
    matplotlib.figure.Figure
    """
    top = df["iso_country"].value_counts().head(top_n)

    fig, ax = plt.subplots(figsize=(8, 6))
    palette = sns.color_palette("mako", len(top))
    bars = ax.barh(top.index[::-1], top.values[::-1], color=palette, edgecolor="#0d0d1a")
    ax.bar_label(bars, fmt="%d", color="white", fontsize=9)
    ax.set_title(f"Top {top_n} Countries by Airport Count", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Number of Airports", fontsize=11)
    ax.set_ylabel("Country Code", fontsize=11)
    _apply_dark_style(ax, fig)
    fig.tight_layout()
    return fig


def plot_continent_scatter(df: pd.DataFrame) -> plt.Figure:
    """
    Scatter plot of airport locations (longitude vs latitude) coloured by continent.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned airports DataFrame.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    continents = df["continent"].dropna().unique() if "continent" in df.columns else []
    for cont in sorted(continents):
        sub = df[df["continent"] == cont]
        color = CONTINENT_COLORS.get(cont, "#cccccc")
        ax.scatter(
            sub["longitude_deg"], sub["latitude_deg"],
            s=6, alpha=0.7, color=color, label=cont
        )

    ax.set_title("Airport Locations by Continent", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Longitude (°)", fontsize=11)
    ax.set_ylabel("Latitude (°)", fontsize=11)
    ax.legend(
        title="Continent", fontsize=9, title_fontsize=9,
        framealpha=0.3, facecolor="#13132b", edgecolor="#334466",
        labelcolor="white"
    )
    _apply_dark_style(ax, fig)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------
# Route-specific charts
# ------------------------------------------------------------------

def plot_time_breakdown(leg_df: pd.DataFrame, title: str = "Time Breakdown") -> go.Figure:
    """
    Plotly pie chart showing how total time is split between flight, refuel, and customs.

    Parameters
    ----------
    leg_df : pd.DataFrame
        Output of routing.describe_path().
    title : str
        Figure title.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    fly_total = leg_df["Flight Time (h)"].sum()
    refuel_total = leg_df["Refuel (h)"].sum()
    customs_total = leg_df["Customs (h)"].sum()

    labels = ["✈️ Flying", "⛽ Refuelling", "🛂 Customs"]
    values = [fly_total, refuel_total, customs_total]
    colors = ["#118AB2", "#06D6A0", "#FFD166"]

    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        marker=dict(colors=colors, line=dict(color="#0d0d1a", width=2)),
        textinfo="label+percent+value",
        textfont=dict(size=13, color="white"),
        hovertemplate="%{label}: %{value:.1f} h (%{percent})<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="white")),
        paper_bgcolor="#0d0d1a",
        plot_bgcolor="#0d0d1a",
        font=dict(color="white"),
        legend=dict(bgcolor="rgba(20,20,40,0.8)", bordercolor="#444466"),
        margin=dict(l=20, r=20, t=50, b=20),
        height=380,
    )
    return fig


def plot_reachable_by_continent(
    reachable_indices: List[int],
    df: pd.DataFrame,
) -> plt.Figure:
    """
    Bar chart of the number of reachable airports per continent.

    Parameters
    ----------
    reachable_indices : list[int]
        Indices of reachable airports (from BFS farthest search).
    df : pd.DataFrame
        Cleaned airports DataFrame.

    Returns
    -------
    matplotlib.figure.Figure
    """
    sub = df.iloc[reachable_indices]
    if "continent" not in sub.columns:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No continent data", ha="center", va="center", color="white")
        return fig

    counts = sub["continent"].value_counts()
    colors = [CONTINENT_COLORS.get(c, "#cccccc") for c in counts.index]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="#0d0d1a", linewidth=1.5)
    ax.bar_label(bars, fmt="%d", color="white", fontsize=10, fontweight="bold")
    ax.set_title("Reachable Airports by Continent", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Continent", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    _apply_dark_style(ax, fig)
    fig.tight_layout()
    return fig


def plot_leg_distances(leg_df: pd.DataFrame) -> go.Figure:
    """
    Bar chart of distance per leg of a route.

    Parameters
    ----------
    leg_df : pd.DataFrame
        Output of routing.describe_path().

    Returns
    -------
    plotly.graph_objects.Figure
    """
    fig = go.Figure(go.Bar(
        x=leg_df["Step"].astype(str),
        y=leg_df["Distance (km)"],
        marker=dict(
            color=leg_df["Distance (km)"],
            colorscale="Viridis",
            line=dict(color="#0d0d1a", width=1),
        ),
        text=leg_df["Distance (km)"].round(0).astype(int).astype(str) + " km",
        textposition="outside",
        textfont=dict(color="white", size=10),
        hovertemplate="Leg %{x}<br>%{y:.0f} km<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text="Distance per Leg", font=dict(size=16, color="white")),
        xaxis=dict(title="Leg #", color="white", showgrid=False),
        yaxis=dict(title="Distance (km)", color="white", gridcolor="#222244"),
        paper_bgcolor="#0d0d1a",
        plot_bgcolor="#0d0d1a",
        font=dict(color="white"),
        margin=dict(l=20, r=20, t=50, b=40),
        height=350,
    )
    return fig
