"""
routing.py
==========
Implements routing algorithms on the airport graph.

Provides:
- BFS for minimum-stop routes
- Dijkstra for minimum-time routes
- BFS-based farthest-airport search within a stop limit

Travel time formula
-------------------
  flight_time  = distance_km / 500          (1 hour per 500 km)
  refuel_time  = 1 hour per landing (every stop, including destination)
  customs_time = user-defined hours if the destination country ≠ departure country

The refuel time is paid at every landing (including the final destination).
Customs is paid whenever you land in a NEW country compared to the airport
you just departed from.
"""

import heapq
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ------------------------------------------------------------------
# Type aliases
# ------------------------------------------------------------------
AdjList = Dict[int, List[Tuple[int, float]]]  # {node: [(neighbour, dist_km)]}
Path = List[int]                               # sequence of airport indices


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _flight_hours(dist_km: float) -> float:
    """Return in-air flight time in hours for a given distance (1 h per 500 km)."""
    return dist_km / 500.0


def _leg_time(
    dist_km: float,
    country_from: str,
    country_to: str,
    customs_hours: float,
) -> float:
    """
    Compute travel time for one flight leg.

    Parameters
    ----------
    dist_km : float
        Distance of this leg in kilometres.
    country_from : str
        ISO country code of the departure airport.
    country_to : str
        ISO country code of the arrival airport.
    customs_hours : float
        Extra hours charged for a border crossing.

    Returns
    -------
    float
        Total hours for this leg: flight + 1 h refuel (+ customs if applicable).
    """
    time = _flight_hours(dist_km) + 1.0  # 1 h refuel at destination
    if country_from != country_to:
        time += customs_hours
    return time


def _haversine_between(df: pd.DataFrame, idx_a: int, idx_b: int) -> float:
    """
    Compute the haversine distance between two airports by their DataFrame indices.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned airports DataFrame.
    idx_a, idx_b : int
        Row indices in df.

    Returns
    -------
    float
        Distance in kilometres.
    """
    lat1 = np.radians(df.at[idx_a, "latitude_deg"])
    lon1 = np.radians(df.at[idx_a, "longitude_deg"])
    lat2 = np.radians(df.at[idx_b, "latitude_deg"])
    lon2 = np.radians(df.at[idx_b, "longitude_deg"])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


# ------------------------------------------------------------------
# BFS — minimum stops
# ------------------------------------------------------------------

def bfs_min_stops(
    adjacency: AdjList,
    df: pd.DataFrame,
    source: int,
    target: int,
) -> Optional[Path]:
    """
    Find the path with the fewest intermediate stops using BFS.

    Parameters
    ----------
    adjacency : AdjList
        Graph adjacency list from graph.build_graph().
    df : pd.DataFrame
        Cleaned airports DataFrame.
    source : int
        Index of the departure airport.
    target : int
        Index of the destination airport.

    Returns
    -------
    list[int] or None
        Ordered list of airport indices forming the minimum-stop path,
        or None if no path exists.
    """
    if source == target:
        return [source]

    visited = {source}
    queue: deque[List[int]] = deque([[source]])

    while queue:
        path = queue.popleft()
        current = path[-1]

        for neighbour, _ in adjacency.get(current, []):
            if neighbour in visited:
                continue
            new_path = path + [neighbour]
            if neighbour == target:
                return new_path
            visited.add(neighbour)
            queue.append(new_path)

    return None


# ------------------------------------------------------------------
# Dijkstra — minimum time
# ------------------------------------------------------------------

def dijkstra_min_time(
    adjacency: AdjList,
    df: pd.DataFrame,
    source: int,
    target: int,
    customs_hours: float = 2.0,
) -> Tuple[Optional[Path], float]:
    """
    Find the minimum total travel time path using Dijkstra's algorithm.

    Parameters
    ----------
    adjacency : AdjList
        Graph adjacency list from graph.build_graph().
    df : pd.DataFrame
        Cleaned airports DataFrame.
    source : int
        Index of the departure airport.
    target : int
        Index of the destination airport.
    customs_hours : float
        Extra hours added per border crossing (default 2.0).

    Returns
    -------
    tuple[list[int] | None, float]
        (path, total_hours). path is None if the destination is unreachable.
    """
    if source == target:
        return [source], 0.0

    # heap entries: (cumulative_time, node, path)
    heap: List[Tuple[float, int, List[int]]] = [(0.0, source, [source])]
    best_time: Dict[int, float] = {source: 0.0}

    while heap:
        time, node, path = heapq.heappop(heap)

        if node == target:
            return path, time

        if time > best_time.get(node, float("inf")):
            continue

        country_from = df.at[node, "iso_country"]

        for neighbour, dist_km in adjacency.get(node, []):
            country_to = df.at[neighbour, "iso_country"]
            leg = _leg_time(dist_km, country_from, country_to, customs_hours)
            new_time = time + leg

            if new_time < best_time.get(neighbour, float("inf")):
                best_time[neighbour] = new_time
                heapq.heappush(heap, (new_time, neighbour, path + [neighbour]))

    return None, float("inf")


# ------------------------------------------------------------------
# BFS limited by stops — farthest reachable airport
# ------------------------------------------------------------------

def bfs_farthest(
    adjacency: AdjList,
    df: pd.DataFrame,
    source: int,
    max_stops: int,
) -> Tuple[Optional[int], float, Path]:
    """
    Find the farthest airport (by straight-line distance) reachable within
    at most `max_stops` intermediate stops.

    "Stops" here counts intermediate airports only (not the departure).
    So max_stops=10 allows paths of length up to 11 edges (12 airports total).

    Parameters
    ----------
    adjacency : AdjList
        Graph adjacency list.
    df : pd.DataFrame
        Cleaned airports DataFrame.
    source : int
        Index of the departure airport.
    max_stops : int
        Maximum number of intermediate stops.

    Returns
    -------
    tuple[int | None, float, list[int]]
        (farthest_airport_index, distance_km, path_to_farthest)
    """
    from graph import compute_all_distances_from
    all_distances = compute_all_distances_from(df, source)

    # best_stops_to[node] = fewest edge-hops to reach node from source
    best_stops_to: Dict[int, int] = {source: 0}
    best_path_to: Dict[int, List[int]] = {source: [source]}

    queue: deque[Tuple[int, List[int]]] = deque([(source, [source])])

    while queue:
        node, path = queue.popleft()
        stops_so_far = len(path) - 1

        if stops_so_far >= max_stops + 1:
            continue

        for neighbour, _ in adjacency.get(node, []):
            new_stops = stops_so_far + 1
            if new_stops < best_stops_to.get(neighbour, float("inf")):
                best_stops_to[neighbour] = new_stops
                new_path = path + [neighbour]
                best_path_to[neighbour] = new_path
                queue.append((neighbour, new_path))

    reachable = [idx for idx in best_stops_to if idx != source]
    if not reachable:
        return None, 0.0, [source]

    farthest_idx = int(np.argmax([all_distances[i] for i in reachable]))
    farthest_idx = reachable[farthest_idx]
    farthest_dist = float(all_distances[farthest_idx])
    farthest_path = best_path_to[farthest_idx]

    return farthest_idx, farthest_dist, farthest_path


# ------------------------------------------------------------------
# Path description
# ------------------------------------------------------------------

def describe_path(
    path: Path,
    df: pd.DataFrame,
    customs_hours: float = 2.0,
) -> pd.DataFrame:
    """
    Build a human-readable DataFrame describing each leg of a route.

    Parameters
    ----------
    path : list[int]
        Sequence of airport row indices.
    df : pd.DataFrame
        Cleaned airports DataFrame.
    customs_hours : float
        Hours added per border crossing.

    Returns
    -------
    pd.DataFrame
        One row per leg with columns: Step, From, To, Country From,
        Country To, Distance (km), Flight Time (h), Customs (h),
        Refuel (h), Leg Time (h), Cumulative Time (h).
    """
    rows = []
    cumulative = 0.0

    for i in range(len(path) - 1):
        a_idx = path[i]
        b_idx = path[i + 1]
        a = df.iloc[a_idx]
        b = df.iloc[b_idx]

        dist = _haversine_between(df, a_idx, b_idx)
        fly = _flight_hours(dist)
        customs = customs_hours if a["iso_country"] != b["iso_country"] else 0.0
        refuel = 1.0
        leg = fly + customs + refuel
        cumulative += leg

        a_code = a.get("iata_code") if pd.notna(a.get("iata_code")) else a["ident"]
        b_code = b.get("iata_code") if pd.notna(b.get("iata_code")) else b["ident"]

        rows.append({
            "Step": i + 1,
            "From": f"{a['name']} ({a_code})",
            "To": f"{b['name']} ({b_code})",
            "Country From": a["iso_country"],
            "Country To": b["iso_country"],
            "Distance (km)": round(dist, 1),
            "Flight Time (h)": round(fly, 2),
            "Customs (h)": round(customs, 2),
            "Refuel (h)": round(refuel, 2),
            "Leg Time (h)": round(leg, 2),
            "Cumulative Time (h)": round(cumulative, 2),
        })

    return pd.DataFrame(rows)


def total_time(leg_df: pd.DataFrame) -> float:
    """Return the total journey time from a describe_path() DataFrame."""
    if leg_df.empty:
        return 0.0
    return float(leg_df["Cumulative Time (h)"].iloc[-1])


def total_distance(leg_df: pd.DataFrame) -> float:
    """Return the total distance from a describe_path() DataFrame."""
    if leg_df.empty:
        return 0.0
    return float(leg_df["Distance (km)"].sum())
