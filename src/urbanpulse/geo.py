"""Official TLC zone polygons -> centroids, areas, adjacency, distances."""

from dataclasses import dataclass

import geopandas as gpd
import numpy as np

from .config import PROCESSED, RAW
from .preprocessing import manhattan_zones

GEOJSON = PROCESSED / "manhattan_zones.geojson"
FEET_PER_KM = 3280.84


@dataclass(frozen=True)
class ZoneGeo:
    zones: list[int]
    lat: np.ndarray
    lon: np.ndarray
    area_km2: np.ndarray
    adjacency: np.ndarray  # row-normalised; all-zero row for zones with no land neighbour
    distance_km: np.ndarray


def zone_frame() -> gpd.GeoDataFrame:
    """Manhattan zone polygons in the source CRS (EPSG:2263, feet), one row per zone id."""
    names = manhattan_zones()
    gdf = gpd.read_file(f"zip://{(RAW / 'taxi_zones.zip').as_posix()}!taxi_zones/taxi_zones.shp")
    gdf = gdf[gdf["LocationID"].isin(list(names))].dissolve("LocationID").sort_index()
    missing = set(names) - set(gdf.index)
    if missing:
        raise ValueError(f"Shapefile lacks zones {missing}")
    gdf["name"] = [names[i] for i in gdf.index]
    return gdf[["name", "geometry"]]


def load_geo() -> ZoneGeo:
    gdf = zone_frame()
    geom = gdf.geometry
    cent = geom.centroid
    ll = cent.to_crs(4326)
    # Digitised borders leave slivers between touching zones, so allow a 100 ft gap.
    adj = np.array([(geom.distance(g) < 100).to_numpy() for g in geom], dtype="float32")
    np.fill_diagonal(adj, 0)
    adj /= np.maximum(adj.sum(1, keepdims=True), 1)
    dist = np.array([cent.distance(c).to_numpy() for c in cent]) / FEET_PER_KM
    return ZoneGeo(
        zones=[int(i) for i in gdf.index],
        lat=ll.y.to_numpy("float32"),
        lon=ll.x.to_numpy("float32"),
        area_km2=(geom.area / FEET_PER_KM**2).to_numpy("float32"),
        adjacency=adj,
        distance_km=dist.astype("float32"),
    )


def write_geojson() -> None:
    gdf = zone_frame()
    gdf["geometry"] = gdf.geometry.simplify(40)
    gdf.reset_index().to_crs(4326).to_file(GEOJSON, driver="GeoJSON", COORDINATE_PRECISION=5)
