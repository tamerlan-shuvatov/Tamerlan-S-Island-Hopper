"""
app.py
======
Island Hopper — Streamlit web application.

Answers three questions about the OurAirports dataset:
  1. Can we reach Sydney from Milan Malpensa? How many stops and how long?
  2. What is the minimum-time route between any two airports?
  3. Which is the farthest airport reachable within N stops?

Run with:
    streamlit run app.py
"""

import time
import warnings
from collections import deque

import pandas as pd
import streamlit as st

from data_loader import load_airports
from graph import build_graph
from routing import (
    bfs_min_stops,
    dijkstra_min_time,
    bfs_farthest,
    describe_path,
    total_time,
    total_distance,
)
from visualizations import (
    plot_route_map,
    plot_time_breakdown,
    plot_leg_distances,
    plot_airport_types,
    plot_airports_by_country,
    plot_continent_scatter,
    plot_reachable_by_continent,
)

warnings.filterwarnings("ignore")

# ── Page config ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Island Hopper ✈️",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inline CSS — dark premium theme ───────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0d0d1a;
    color: #e0e0f0;
}
h1, h2, h3, h4 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #e0e0f0 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0f23 0%, #161630 100%);
    border-right: 1px solid #252550;
}
[data-testid="stSidebar"] * { color: #ffffff !important; }

/* Metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #161635, #1e1e45);
    border: 1px solid #2a2a60;
    border-radius: 12px;
    padding: 16px 20px;
}
[data-testid="stMetricLabel"] { color: #9090b8 !important; font-size: 13px !important; }
[data-testid="stMetricValue"] { color: #06D6A0 !important; font-size: 28px !important; font-weight: 700 !important; }

/* Tabs */
[data-testid="stTabs"] [role="tab"] { color: #9090b8; font-weight: 600; font-size: 15px; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: #06D6A0 !important;
    border-bottom: 3px solid #06D6A0;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #118AB2, #06D6A0);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 10px 28px;
    transition: all 0.3s ease;
    box-shadow: 0 4px 15px rgba(6, 214, 160, 0.25);
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(6, 214, 160, 0.4);
}

/* Selectbox */
[data-baseweb="select"] * { color: #ffffff !important; }
[data-testid="stSelectbox"] > div > div { background-color: #1a1a35; border-color: #2a2a60; }
[data-baseweb="popover"] li { background-color: #1a1a35 !important; }
[data-baseweb="popover"] li:hover { background-color: #2a2a55 !important; }

/* Misc */
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
hr { border-color: #252550; }
code { background-color: #1a1a35 !important; color: #06D6A0 !important; }
</style>
""", unsafe_allow_html=True)


# ── Helper functions ───────────────────────────────────────────────

def node_index(df: pd.DataFrame, ident: str) -> int:
    """Return the DataFrame row index for an airport ident."""
    rows = df[df["ident"] == ident].index.tolist()
    return rows[0] if rows else -1


def hours_to_hm(hours: float) -> str:
    """Convert decimal hours to 'Xh Ym' string."""
    h, m = int(hours), int(round((hours % 1) * 60))
    return f"{h}h {m:02d}m"


def stops_count(path: list) -> int:
    """Return number of intermediate stops in a path."""
    return max(0, len(path) - 2)


def count_reachable(adjacency: dict, source: int, max_stops: int) -> set:
    """BFS returning the set of all airport indices reachable within max_stops."""
    visited = {source}
    queue = deque([(source, 0)])
    while queue:
        node, depth = queue.popleft()
        if depth >= max_stops + 1:
            continue
        for nb, _ in adjacency.get(node, []):
            if nb not in visited:
                visited.add(nb)
                queue.append((nb, depth + 1))
    return visited


def show_route_results(path, total_h, leg_df, elapsed_ms, cmap, title):
    """Render metrics, map, table, and charts for one route result."""
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🛑 Stops", stops_count(path))
    c2.metric("⏰ Total Time", hours_to_hm(total_h))
    c3.metric("📏 Total Distance", f"{total_distance(leg_df):,.0f} km")
    c4.metric("🧮 Computed in", f"{elapsed_ms:.0f} ms")

    st.plotly_chart(plot_route_map(path, df, title), use_container_width=True)

    with st.expander("📋 Stop-by-Stop Details", expanded=True):
        st.dataframe(
            leg_df.style.background_gradient(
                subset=["Distance (km)", "Leg Time (h)"], cmap=cmap
            ),
            use_container_width=True,
            hide_index=True,
        )

    col_l, col_r = st.columns(2)
    with col_l:
        st.plotly_chart(plot_time_breakdown(leg_df, f"{title} — Time Breakdown"),
                        use_container_width=True)
    with col_r:
        st.plotly_chart(plot_leg_distances(leg_df), use_container_width=True)


# ── Header ─────────────────────────────────────────────────────────
st.markdown(
    "<h1 style='text-align:center'>✈️ Island Hopper</h1>"
    "<p style='text-align:center; color:#9090b8'>Find the optimal flight path "
    "between airports worldwide using real data</p>",
    unsafe_allow_html=True,
)
st.divider()

# ── Load data ──────────────────────────────────────────────────────
df = load_airports()

# ── Sidebar ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Plane Configuration")
    st.divider()

    max_range_km = st.slider(
        "🛩️ Max range (km)", 500, 8000, 3000, 100,
        help="Maximum distance your plane can fly without refuelling.",
    )
    customs_hours = st.slider(
        "🛂 Customs delay (hours)", 0.0, 8.0, 2.0, 0.5,
        help="Extra hours added when landing in a different country.",
    )

    st.divider()
    st.markdown("## 🛫 Route Settings")

    df["display"] = df["name"] + " (" + df["iata_code"].fillna(df["ident"]) + ") — " + df["iso_country"]
    labels = df["display"].tolist()
    idents = df["ident"].tolist()
    label_to_ident = dict(zip(labels, idents))
    ident_to_label = dict(zip(idents, labels))

    dep_label = st.selectbox("🛫 Departure Airport", labels,
                             index=labels.index(ident_to_label["LIMC"]), key="dep")
    arr_label = st.selectbox("🛬 Destination Airport", labels,
                             index=labels.index(ident_to_label["YSSY"]), key="arr")

    dep_ident = label_to_ident[dep_label]
    arr_ident = label_to_ident[arr_label]

    st.divider()
    st.markdown("## 🌍 Farthest Airport")
    max_stops_farthest = st.slider("Max stops", 1, 20, 10)

    st.divider()
    st.caption("Data: [OurAirports](https://ourairports.com/data/)")

# ── Build graph ────────────────────────────────────────────────────
adjacency = build_graph(df, max_range_km)

dep_idx = node_index(df, dep_ident)
arr_idx = node_index(df, arr_ident)
dep_row = df.iloc[dep_idx]
arr_row = df.iloc[arr_idx]

# ── Tabs ───────────────────────────────────────────────────────────
tab_route, tab_farthest, tab_data = st.tabs([
    "🗺️ Route Finder", "🌍 Farthest Airport", "📊 Data Explorer"
])


# ══════════════════════════════════════════════════════════════════
# TAB 1 — ROUTE FINDER
# ══════════════════════════════════════════════════════════════════
with tab_route:
    col_a, col_b = st.columns(2)
    col_a.info(f"🛫 **{dep_row['name']}**  \n{dep_row['iso_country']} · {dep_row['type'].replace('_', ' ').title()}")
    col_b.info(f"🛬 **{arr_row['name']}**  \n{arr_row['iso_country']} · {arr_row['type'].replace('_', ' ').title()}")

    if st.button("🚀 Find Routes", key="find_route"):
        if dep_idx == arr_idx:
            st.warning("Departure and destination are the same airport!")
        else:
            with st.spinner("🔍 Running BFS (minimum stops)…"):
                t0 = time.time()
                bfs_path = bfs_min_stops(adjacency, df, dep_idx, arr_idx)
                bfs_ms = (time.time() - t0) * 1000

            with st.spinner("⏱️ Running Dijkstra (minimum time)…"):
                t0 = time.time()
                dijk_path, dijk_h = dijkstra_min_time(adjacency, df, dep_idx, arr_idx, customs_hours)
                dijk_ms = (time.time() - t0) * 1000

            if bfs_path is None and dijk_path is None:
                st.error("❌ No route found. Try increasing the maximum range.")
            else:
                st.markdown("### ✅ Minimum-Stop Route (BFS)")
                if bfs_path:
                    bfs_legs = describe_path(bfs_path, df, customs_hours)
                    show_route_results(bfs_path, total_time(bfs_legs), bfs_legs, bfs_ms, "Blues", "Minimum-Stop Route")
                else:
                    st.error("No path found with BFS.")

                st.divider()

                st.markdown("### ⚡ Minimum-Time Route (Dijkstra)")
                if dijk_path:
                    dijk_legs = describe_path(dijk_path, df, customs_hours)
                    if bfs_path != dijk_path:
                        st.info("💡 The minimum-time route differs from the minimum-stop route — Dijkstra found a faster path by avoiding costly customs delays.")
                    else:
                        st.success("✅ Both algorithms found the same route — optimal in both stops and time!")
                    show_route_results(dijk_path, dijk_h, dijk_legs, dijk_ms, "Greens", "Minimum-Time Route")
                else:
                    st.error("No path found with Dijkstra.")
    else:
        st.info("🌐 Configure your plane in the sidebar and click **Find Routes**.\n\nDefault: Milan Malpensa → Sydney Kingsford Smith")


# ══════════════════════════════════════════════════════════════════
# TAB 2 — FARTHEST AIRPORT
# ══════════════════════════════════════════════════════════════════
with tab_farthest:
    st.markdown(f"### 🌍 Farthest Airport from **{dep_row['name']}**")
    st.caption(f"At most {max_stops_farthest} stops · {max_range_km} km range")

    if st.button("🔍 Search Farthest Airport", key="find_farthest"):
        with st.spinner(f"BFS exploring up to {max_stops_farthest} stops…"):
            t0 = time.time()
            far_idx, far_dist, far_path = bfs_farthest(adjacency, df, dep_idx, max_stops_farthest)
            elapsed = time.time() - t0

        if far_idx is None:
            st.error("No airports reachable. Try increasing range or stop count.")
        else:
            far_row = df.iloc[far_idx]
            far_legs = describe_path(far_path, df, customs_hours)
            reachable = count_reachable(adjacency, dep_idx, max_stops_farthest)

            st.success(
                f"🏆 **Farthest airport:** {far_row['name']}  \n"
                f"{far_row['iso_country']} · {far_row.get('municipality', '')} · "
                f"{far_row['type'].replace('_', ' ').title()}"
            )

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("📏 Distance", f"{far_dist:,.0f} km")
            c2.metric("🛑 Stops", stops_count(far_path))
            c3.metric("⏰ Travel Time", hours_to_hm(total_time(far_legs)))
            c4.metric("🌐 Reachable", f"{len(reachable) - 1:,}")
            c5.metric("🧮 Time", f"{elapsed:.1f}s")

            st.plotly_chart(
                plot_route_map(far_path, df, f"Route to {far_row['name']}"),
                use_container_width=True,
            )

            with st.expander("📋 Route Details", expanded=True):
                st.dataframe(
                    far_legs.style.background_gradient(
                        subset=["Distance (km)", "Leg Time (h)"], cmap="Purples"
                    ),
                    use_container_width=True, hide_index=True,
                )

            col_l, col_r = st.columns(2)
            with col_l:
                st.pyplot(plot_reachable_by_continent(list(reachable - {dep_idx}), df))
            with col_r:
                st.plotly_chart(plot_time_breakdown(far_legs, "Time Breakdown"),
                                use_container_width=True)
    else:
        st.info("🌍 Click **Search Farthest Airport** to begin.")


# ══════════════════════════════════════════════════════════════════
# TAB 3 — DATA EXPLORER
# ══════════════════════════════════════════════════════════════════
with tab_data:
    st.markdown("### 📊 OurAirports Dataset Explorer")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("✈️ Total Airports", f"{len(df):,}")
    c2.metric("🏢 Large", f"{(df['type'] == 'large_airport').sum():,}")
    c3.metric("🛩️ Medium", f"{(df['type'] == 'medium_airport').sum():,}")
    c4.metric("🌍 Countries", f"{df['iso_country'].nunique():,}")

    st.divider()

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("#### Airport Types")
        st.pyplot(plot_airport_types(df))
    with col_r:
        st.markdown("#### Top Countries")
        top_n = st.slider("Show top N", 5, 30, 20, key="top_n")
        st.pyplot(plot_airports_by_country(df, top_n))

    st.divider()
    st.markdown("#### Geographic Distribution")
    st.pyplot(plot_continent_scatter(df))

    st.divider()
    st.markdown("#### 🗂️ Airport Data")
    search = st.text_input("🔍 Filter by name, country or ICAO code", placeholder="e.g. Milan, US, LIMC")
    display_cols = [c for c in ["ident", "name", "type", "iso_country", "municipality",
                                "latitude_deg", "longitude_deg", "iata_code"] if c in df.columns]
    view = df[display_cols].copy()
    if search:
        mask = (df["name"].str.contains(search, case=False, na=False) |
                df["iso_country"].str.contains(search, case=False, na=False) |
                df["ident"].str.contains(search, case=False, na=False))
        view = view[mask]
    st.dataframe(view.head(200), use_container_width=True, hide_index=True)
    st.caption(f"Showing {min(200, len(view))} of {len(view)} airports")

    st.divider()
    st.markdown("#### 📈 Descriptive Statistics")
    st.dataframe(df[["latitude_deg", "longitude_deg"]].describe().round(3))
