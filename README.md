# ✈️ Island Hopper

An interactive flight-path planner built as a **Streamlit web application**, using the [OurAirports](https://ourairports.com/data/) dataset.

> **Course**: Coding for Data Science and Data Management, A.Y. 2026/27  
> **Project**: #8 — Island Hopper

---

## 📌 Problem Statement

Given a small plane that:
- Can only land at **large and medium airports**
- Has a **predefined maximum range** (in km)
- Takes **1 hour per 500 km** of flight
- Needs **1 hour for refuelling** at each stop
- Requires **customs time** when landing in a different country

**Questions answered:**
1. Starting from **Milan Malpensa (LIMC)**, is it possible to reach **Sydney (YSSY)**?
2. How many stops and how much time are needed **at minimum**?
3. Which is the **farthest airport** reachable with **at most 10 stops**?

---

## 🗂️ Project Structure

```
island-hopper/
├── app.py               # Main Streamlit entry point
├── data_loader.py       # Downloads and cleans OurAirports CSV
├── graph.py             # Builds spatial adjacency graph (scipy BallTree)
├── routing.py           # BFS (min-stops) & Dijkstra (min-time) algorithms
├── visualizations.py    # Plotly globe map + matplotlib/seaborn charts
├── requirements.txt     # Python dependencies
├── README.md            # This file
└── .gitignore
```

---

## 📦 Data Source

- **OurAirports** dataset: `airports.csv`
- Automatically downloaded at startup from the [OurAirports GitHub mirror](https://davidmegginson.github.io/ourairports-data/airports.csv)
- The file is **not committed** to the repository (see `.gitignore`)

---

## 🔧 Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/island-hopper.git
cd island-hopper
```

### 2. Create a virtual environment (recommended)
```bash
python3 -m venv .venv
source .venv/bin/activate   # macOS/Linux
.venv\Scripts\activate      # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the application
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`. On first run, it will automatically download the airports dataset (~5 MB).

---

## 🧰 Libraries Used

| Library | Purpose |
|---|---|
| `pandas` | Data loading, filtering, manipulation |
| `numpy` | Haversine distance calculations |
| `scipy` | BallTree spatial indexing for efficient graph construction |
| `plotly` | Interactive globe map with route arcs |
| `matplotlib` | Statistical bar charts |
| `seaborn` | Distribution and scatter plots |
| `streamlit` | Web application framework |
| `requests` | Downloading the dataset |

---

## 🗺️ App Pages

1. **Route Finder** — Find the minimum-stop and minimum-time route between any two airports
2. **Farthest Airport Explorer** — Discover the farthest reachable airport within N stops
3. **Data Explorer** — Visualize airport distributions worldwide

---

## ⚙️ Algorithm Details

### Time Calculation
```
flight_time = distance_km / 500          (hours)
refuel_time = 1 hour per stop
customs_time = user_defined hours if country changes
total_time = flight_time + refuel_time + customs_time
```

### Graph Construction
- Airports are nodes; edges connect airports within `max_range` km
- Uses `scipy.spatial.BallTree` with haversine metric for O(n log n) neighbor lookup

### Routing
- **BFS** → minimum number of stops
- **Dijkstra** → minimum total travel time (using `heapq`)
