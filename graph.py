"""
graph.py
========
Builds a spatial adjacency graph of airports based on a maximum flying range.

Uses scipy's cKDTree for efficient nearest-neighbour lookup, avoiding an
O(n²) brute-force search over thousands of airports.
"""

import numpy as np
import pandas as pd
import streamlit as st
from scipy.spatial import cKDTree
from typing import Dict, List, Tuple

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return the great-circle distance in km between two points (degrees)."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def compute_all_distances_from(df: pd.DataFrame, origin_idx: int) -> np.ndarray:
    """Return haversine distances in km from one airport to every other airport.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned airports DataFrame.
    origin_idx : int
        Row index of the origin airport.

    Returns
    -------
    np.ndarray, shape (n,)
    """
    lat0 = np.radians(df.at[origin_idx, "latitude_deg"])
    lon0 = np.radians(df.at[origin_idx, "longitude_deg"])
    coords = np.radians(df[["latitude_deg", "longitude_deg"]].values)

    dlat = coords[:, 0] - lat0
    dlon = coords[:, 1] - lon0
    a = np.sin(dlat / 2) ** 2 + np.cos(lat0) * np.cos(coords[:, 0]) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


@st.cache_data(show_spinner="🔧 Building airport graph…")
def build_graph(df: pd.DataFrame, max_range_km: float) -> Dict[int, List[Tuple[int, float]]]:
    """Build an adjacency list where an edge exists if two airports are within max_range_km.

    Uses a cKDTree with a degree-based pre-filter, then verifies with the
    exact haversine formula to avoid expensive pairwise comparisons.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned airports DataFrame.
    max_range_km : float
        Maximum plane range in kilometres.

    Returns
    -------
    dict[int, list[tuple[int, float]]]
        {airport_index: [(neighbour_index, distance_km), ...]}
    """
    coords = df[["latitude_deg", "longitude_deg"]].values
    tree = cKDTree(coords)
    max_range_deg = max_range_km / 111.0  # 1° ≈ 111 km — conservative pre-filter

    adjacency: Dict[int, List[Tuple[int, float]]] = {i: [] for i in range(len(df))}

    for i, (lat1, lon1) in enumerate(coords):
        for j in tree.query_ball_point(coords[i], max_range_deg):
            if j == i:
                continue
            dist = haversine_km(lat1, lon1, *coords[j])
            if dist <= max_range_km:
                adjacency[i].append((j, dist))

    return adjacency
