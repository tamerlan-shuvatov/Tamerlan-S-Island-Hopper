"""
data_loader.py
==============
Handles downloading and preprocessing the OurAirports dataset.

The airports.csv file is downloaded from the OurAirports GitHub mirror
and cached locally. Only large and medium airports with valid coordinates
are retained for use in the routing graph.
"""

import os
import pandas as pd
import requests
import streamlit as st

# URL of the OurAirports dataset (GitHub mirror — always publicly accessible)
AIRPORTS_URL = "https://davidmegginson.github.io/ourairports-data/airports.csv"
LOCAL_CACHE = "airports_cache.csv"

# Airport types allowed for landing
ALLOWED_TYPES = {"large_airport", "medium_airport"}


def download_airports(url: str = AIRPORTS_URL, cache_path: str = LOCAL_CACHE) -> pd.DataFrame:
    """
    Download the OurAirports airports.csv file and cache it locally.

    If a local cache already exists, it is loaded directly without
    re-downloading.

    Parameters
    ----------
    url : str
        URL to download the CSV from.
    cache_path : str
        Local file path to use as a cache.

    Returns
    -------
    pd.DataFrame
        Raw airports DataFrame.

    Raises
    ------
    requests.exceptions.RequestException
        If the download fails.
    """
    if os.path.exists(cache_path):
        return pd.read_csv(cache_path, low_memory=False)

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    with open(cache_path, "wb") as f:
        f.write(response.content)

    return pd.read_csv(cache_path, low_memory=False)


def clean_airports(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter and clean the raw airports DataFrame.

    Keeps only large and medium airports with valid lat/lon coordinates.
    Resets the index for clean integer indexing.

    Parameters
    ----------
    df : pd.DataFrame
        Raw airports DataFrame from download_airports().

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with columns:
        ident, name, type, latitude_deg, longitude_deg,
        iso_country, municipality, iata_code, continent.
    """
    # Keep only large and medium airports
    df = df[df["type"].isin(ALLOWED_TYPES)].copy()

    # Drop rows with missing coordinates
    df = df.dropna(subset=["latitude_deg", "longitude_deg"])

    # Keep only the columns we need
    cols = [
        "ident", "name", "type", "latitude_deg", "longitude_deg",
        "iso_country", "municipality", "iata_code", "continent"
    ]
    # Some columns may be missing in older dataset versions; use intersection
    cols = [c for c in cols if c in df.columns]
    df = df[cols].copy()

    # Fill missing iata_code with ident
    df["iata_code"] = df["iata_code"].fillna(df["ident"])

    # Coerce lat/lon to numeric (safety)
    df["latitude_deg"] = pd.to_numeric(df["latitude_deg"], errors="coerce")
    df["longitude_deg"] = pd.to_numeric(df["longitude_deg"], errors="coerce")
    df = df.dropna(subset=["latitude_deg", "longitude_deg"])

    df = df.reset_index(drop=True)
    return df


@st.cache_data(show_spinner="📡 Downloading airport data…")
def load_airports() -> pd.DataFrame:
    """
    Load, cache, and return the cleaned airports DataFrame.

    Uses Streamlit's cache to avoid re-loading on every rerun.

    Returns
    -------
    pd.DataFrame
        Cleaned airports DataFrame ready for graph construction.
    """
    raw = download_airports()
    return clean_airports(raw)


def get_airport_by_ident(df: pd.DataFrame, ident: str) -> pd.Series:
    """
    Look up an airport by its ICAO ident code.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned airports DataFrame.
    ident : str
        ICAO identifier (e.g. 'LIMC' for Milan Malpensa).

    Returns
    -------
    pd.Series
        Row corresponding to the airport.

    Raises
    ------
    ValueError
        If the ident is not found in the DataFrame.
    """
    result = df[df["ident"] == ident]
    if result.empty:
        raise ValueError(f"Airport with ident '{ident}' not found.")
    return result.iloc[0]


def get_display_name(row: pd.Series) -> str:
    """
    Return a human-readable display name for an airport.

    Parameters
    ----------
    row : pd.Series
        A row from the airports DataFrame.

    Returns
    -------
    str
        Display name in the format: "Name (IATA/IDENT) — Country".
    """
    code = row.get("iata_code") or row.get("ident", "???")
    name = row.get("name", "Unknown")
    country = row.get("iso_country", "")
    return f"{name} ({code}) — {country}"
