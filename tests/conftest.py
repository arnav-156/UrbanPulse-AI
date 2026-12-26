import numpy as np
import pandas as pd
import pytest

from urbanpulse.geo import ZoneGeo


@pytest.fixture
def geo() -> ZoneGeo:
    """Four zones on a line, 1 km apart; the last is an island with no neighbour."""
    adj = np.array([[0, 1, 0, 0], [0.5, 0, 0.5, 0], [0, 1, 0, 0], [0, 0, 0, 0]], "float32")
    pos = np.arange(4)
    return ZoneGeo(
        zones=[4, 12, 13, 24],
        lat=np.linspace(40.7, 40.8, 4, dtype="float32"),
        lon=np.full(4, -74, "float32"),
        area_km2=np.ones(4, "float32"),
        adjacency=adj,
        distance_km=np.abs(pos[:, None] - pos[None, :]).astype("float32"),
    )


@pytest.fixture
def demand(geo) -> pd.DataFrame:
    """Five weeks of distinct values, so any off-by-one lag is visible."""
    ts = pd.date_range("2026-04-01", periods=96 * 36, freq="15min", name="ts")
    y = np.random.default_rng(0).permutation(len(ts) * 4).reshape(-1, 4).astype("float32")
    return pd.DataFrame(y, index=ts, columns=[str(z) for z in geo.zones])
