"""
Data layer: builds the in-memory graph equivalent of the Neo4j store
(deposits, stations, measurements, NEAR edges) directly from the raw
source CSVs, using the same filtering/deduplication rules as the Neo4j
ingestion pipeline. This in-memory (pandas/NumPy) implementation is the
one that produced every quantitative result in the paper; it is confirmed
behaviorally equivalent to the Neo4j backend on the core benchmark
(see paper, Section on implementation/validation).

Paths below are configurable via environment variables so this module
runs outside the original development environment; defaults match the
repository's expected `data/` layout.
"""
import os

import numpy as np
import pandas as pd

MIN_CSV = os.environ.get("MIN_CSV_PATH", "data/minerals.csv")
# Read directly from the .gz archive -- pandas reads the gzip stream
# directly, so no decompressed copy is needed on disk.
WATER_CSV = os.environ.get("WATER_CSV_PATH", "data/pH_GRQA_all.gz")
# Cache path for the precomputed deposit-station distance matrix
# (1,652 x 92,451 float32, ~611MB) so it is not recomputed on every run.
DIST_MATRIX_PATH = os.environ.get("DIST_MATRIX_CACHE_PATH", "/tmp/dist_km_matrix.npy")

R_EARTH_KM = 6371.0088


def load_deposits():
    d = pd.read_csv(MIN_CSV, dtype=str, low_memory=False)
    d["_lat"] = pd.to_numeric(d["DEPOSIT_LATITUDE_WGS84"], errors="coerce")
    d["_lon"] = pd.to_numeric(d["DEPOSIT_LONGITUDE_WGS84"], errors="coerce")
    dedup = d.groupby("DEPOSIT_UID", dropna=False).first().reset_index()
    dedup = dedup[dedup["_lat"].notna() & dedup["_lon"].notna()].reset_index(drop=True)
    out = dedup[["DEPOSIT_UID", "DEPOSIT_NAME", "DEPOSIT_TYPE",
                 "PRIMARY_COMMODITIES", "SECONDARY_COMMODITIES", "_lat", "_lon",
                 "COUNTRY", "STATE"]].copy()
    out.columns = ["id", "name", "deposit_type", "primary_commodity",
                   "secondary_commodity", "lat", "lon", "country", "state"]
    out["domain"] = "minerals"
    out["entity_id"] = "minerals:" + out["id"]
    return out.reset_index(drop=True)


# site_country is present for 3,163,578 / 3,165,287 raw GRQA rows (99.95%)
# and is identical across every row sharing the same site_id (0 of 92,451
# site_ids show more than one distinct value), so it is a safe, stable
# per-station disambiguator. drainage_region_name is null for 88.6% of rows
# and is not used for this reason.
def load_stations_and_measurements():
    cols = ["site_id", "site_name", "lat_wgs84", "lon_wgs84", "obs_date",
            "obs_value", "obs_iqr_outlier", "site_country"]
    d = pd.read_csv(WATER_CSV, sep=";", usecols=cols, dtype=str, low_memory=False,
                     compression="gzip")
    d["_lat"] = pd.to_numeric(d["lat_wgs84"], errors="coerce")
    d["_lon"] = pd.to_numeric(d["lon_wgs84"], errors="coerce")
    d["_val"] = pd.to_numeric(d["obs_value"], errors="coerce")

    stations = d.groupby("site_id", dropna=False).first().reset_index()
    stations = stations[stations["_lat"].notna() & stations["_lon"].notna()].reset_index(drop=True)
    stations_out = stations[["site_id", "site_name", "_lat", "_lon", "site_country"]].copy()
    stations_out.columns = ["id", "name", "lat", "lon", "country"]
    stations_out["domain"] = "water"
    stations_out["entity_id"] = "water:" + stations_out["id"]

    out_of_range = (d["_val"] < 0) | (d["_val"] > 14) | d["_val"].isna()
    flagged = d["obs_iqr_outlier"].fillna("").str.strip().str.lower() == "yes"
    excluded = out_of_range | flagged
    retained = d.loc[~excluded, ["site_id", "obs_date", "_val"]].copy()
    retained.columns = ["station_id", "date", "value"]
    retained["parameter"] = "pH"
    return stations_out.reset_index(drop=True), retained.reset_index(drop=True)


def _distance_cache_key(deposits, stations):
    # Content-based cache key: a shape-only check (row/column counts) would
    # silently reuse a stale distance matrix after a same-count coordinate
    # edit or a reordering of entities. This key hashes
    # the ordered entity identifiers together with their coordinates, so any
    # change to which entities are present, their order, or their lat/lon
    # invalidates the cache.
    import hashlib
    h = hashlib.sha256()
    h.update(deposits["entity_id"].astype(str).str.cat(sep="|").encode())
    h.update(deposits["lat"].to_numpy(dtype=np.float64).tobytes())
    h.update(deposits["lon"].to_numpy(dtype=np.float64).tobytes())
    h.update(stations["entity_id"].astype(str).str.cat(sep="|").encode())
    h.update(stations["lat"].to_numpy(dtype=np.float64).tobytes())
    h.update(stations["lon"].to_numpy(dtype=np.float64).tobytes())
    return h.hexdigest()


def haversine_matrix(deposits, stations, cache=True):
    key_path = DIST_MATRIX_PATH + ".key"
    if cache:
        import os
        if os.path.exists(DIST_MATRIX_PATH) and os.path.exists(key_path):
            current_key = _distance_cache_key(deposits, stations)
            with open(key_path) as f:
                stored_key = f.read().strip()
            if stored_key == current_key:
                mat = np.load(DIST_MATRIX_PATH)
                if mat.shape == (len(deposits), len(stations)):
                    return mat
    dep_lat = np.radians(deposits["lat"].to_numpy(dtype=np.float64))
    dep_lon = np.radians(deposits["lon"].to_numpy(dtype=np.float64))
    sta_lat = np.radians(stations["lat"].to_numpy(dtype=np.float64))[None, :]
    sta_lon = np.radians(stations["lon"].to_numpy(dtype=np.float64))[None, :]
    cos_sta_lat = np.cos(sta_lat)

    out = np.empty((len(deposits), len(stations)), dtype=np.float32)
    CHUNK = 50
    for start in range(0, len(dep_lat), CHUNK):
        end = min(start + CHUNK, len(dep_lat))
        dlat_c = dep_lat[start:end][:, None]
        dlon_c = dep_lon[start:end][:, None]
        coslat_c = np.cos(dlat_c)
        dlat = sta_lat - dlat_c
        dlon = sta_lon - dlon_c
        a = np.sin(dlat / 2.0) ** 2 + coslat_c * cos_sta_lat * np.sin(dlon / 2.0) ** 2
        c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        out[start:end, :] = (R_EARTH_KM * c).astype(np.float32)
    if cache:
        np.save(DIST_MATRIX_PATH, out)
        with open(key_path, "w") as f:
            f.write(_distance_cache_key(deposits, stations))
    return out


class GraphStore:
    """In-memory equivalent of the Neo4j store, built once and reused."""
    def __init__(self):
        self.deposits = load_deposits()
        self.stations, self.measurements = load_stations_and_measurements()
        self.dist_km = haversine_matrix(self.deposits, self.stations)
        # index for fast entity_id -> row lookup
        self._dep_idx = {eid: i for i, eid in enumerate(self.deposits["entity_id"])}
        self._sta_idx = {eid: i for i, eid in enumerate(self.stations["entity_id"])}
        # pre-group measurements by station for fast traversal
        self._meas_by_station = {k: v for k, v in self.measurements.groupby("station_id")}

    def summary(self):
        return {
            "n_deposits": len(self.deposits),
            "n_stations": len(self.stations),
            "n_measurements_retained": len(self.measurements),
        }


if __name__ == "__main__":
    gs = GraphStore()
    print(gs.summary())
