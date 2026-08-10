from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import xarray as xr
from global_land_mask import globe
from pyproj import Transformer


@dataclass(frozen=True)
class DimNames:
    lon: str
    lat: str
    time: str

# 解决维度名称不一致问题，支持常见的经纬度和时间维度名称
def _resolve_dim_names(cube: xr.DataArray) -> DimNames:
    dim_set = set(cube.dims)

    def _pick(candidates: Iterable[str], label: str) -> str:
        for candidate in candidates:
            if candidate in dim_set:
                return candidate
        raise ValueError(f"Could not infer {label} dimension from {cube.dims}")

    lon_dim = _pick(("lon", "longitude", "X"), "longitude")
    lat_dim = _pick(("lat", "latitude", "Y"), "latitude")
    time_dim = _pick(("Ti", "time", "Time", "t"), "time")
    return DimNames(lon=lon_dim, lat=lat_dim, time=time_dim)

# global_land_mask库要求经度在[-180, 180]范围内，因此需要进行归一化
def _normalize_lon_for_landmask(lon_values: np.ndarray) -> np.ndarray:
    return ((lon_values + 180.0) % 360.0) - 180.0

# 创建陆地/海洋掩膜，陆地为1，海洋为0
def create_land_sea_mask(cube: xr.DataArray) -> np.ndarray:
    dims = _resolve_dim_names(cube)
    lons = cube[dims.lon].values.astype(float)
    lats = cube[dims.lat].values.astype(float)

    # 先 lat 再 lon -> (nlat, nlon)
    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
    lon_grid_norm = _normalize_lon_for_landmask(lon_grid)
    mask = globe.is_land(lat_grid, lon_grid_norm)
    return mask.astype(np.float32)

# 创建纬度权重，权重与纬度的余弦成正比，赤道权重最大，极地权重最小
def create_latitude_weights(cube: xr.DataArray) -> np.ndarray:
    dims = _resolve_dim_names(cube)
    lats = cube[dims.lat].values.astype(float)
    lons = cube[dims.lon].values.astype(float)
    lat_weights = np.abs(np.cos(np.deg2rad(lats)))
    # return np.repeat(lat_weights[np.newaxis, :], len(lons), axis=0).astype(np.float32)
    return np.repeat(lat_weights[:, np.newaxis], len(lons), axis=1).astype(np.float32)


def create_xyz_matrix_3d(cube: xr.DataArray) -> np.ndarray:
    dims = _resolve_dim_names(cube)
    lats = cube[dims.lat].values.astype(float)
    lons = cube[dims.lon].values.astype(float)

    # 先 lat 再 lon -> shape: (nlat, nlon)
    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
    zero_alt = np.zeros_like(lat_grid)

    transformer = Transformer.from_crs(
        "EPSG:4326",
        {"proj": "geocent", "ellps": "WGS84", "datum": "WGS84"},
        always_xy=True,
    )
    x, y, z = transformer.transform(lon_grid, lat_grid, zero_alt)
    return np.stack((x, y, z), axis=-1)

def weighted_center_point(
    weightdata: np.ndarray,
    xyz: np.ndarray,
    landseamask: np.ndarray,
    latitudeinfluence: np.ndarray,
    fill_value: float | int | None,
    additionalmask: np.ndarray | None = None,
    focus: str = "global",
) -> tuple[float, float, float]:
    finite_mask = np.isfinite(weightdata)
    if focus == "land":
        valid_mask = finite_mask & (landseamask != 0)
    elif focus == "sea":
        valid_mask = finite_mask & (landseamask == 0)
    elif focus == "global":
        valid_mask = finite_mask
    else:
        raise ValueError(f"Unsupported focus: {focus!r}. Use 'global', 'land', or 'sea'.")

    if fill_value is not None and np.isfinite(fill_value):
        finite_mask &= (weightdata != fill_value)
        if focus == "global":
            valid_mask = finite_mask
        elif focus == "land":
            valid_mask = finite_mask & (landseamask != 0)
        else:
            valid_mask = finite_mask & (landseamask == 0)

    weights = weightdata.astype(float)
    if additionalmask is not None:
        weights = weights * additionalmask
    weights = weights * latitudeinfluence

    x = xyz[..., 0][valid_mask]
    y = xyz[..., 1][valid_mask]
    z = xyz[..., 2][valid_mask]
    w = weights[valid_mask]

    if x.size == 0:
        return np.nan, np.nan, np.nan

    w_sum = np.sum(w)
    if not np.isfinite(w_sum) or w_sum == 0:
        return np.nan, np.nan, np.nan

    center_x = float(np.average(x, weights=w))
    center_y = float(np.average(y, weights=w))
    center_z = float(np.average(z, weights=w))

    return center_x, center_y, center_z 

# 将cftime时间对象转换为pandas的Timestamp对象，方便后续处理
def cftime_to_datetime(cf_time: object) -> pd.Timestamp:
    year = int(getattr(cf_time, "year"))
    month = int(getattr(cf_time, "month"))
    day = int(getattr(cf_time, "day"))
    return pd.Timestamp(year=year, month=month, day=day)

def weighted_center_time_series(
    cube: xr.DataArray,
    landseamask: np.ndarray | None = None,
    boundingbox: tuple[float, float, float, float] | None = None,
    focus: str = "global",
) -> pd.DataFrame:
    dims = _resolve_dim_names(cube)

    if landseamask is None:
        landseamask = create_land_sea_mask(cube)

    latitudeinfluence = create_latitude_weights(cube)

    boundingmask = None
    if boundingbox is not None:
        minlon, maxlon, minlat, maxlat = boundingbox
        lons = cube[dims.lon].values.astype(float)
        lats = cube[dims.lat].values.astype(float)
        lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
        boundingmask = (
            (lon_grid >= minlon)
            & (lon_grid <= maxlon)
            & (lat_grid >= minlat)
            & (lat_grid <= maxlat)
        ).astype(np.float32)

    xyz = create_xyz_matrix_3d(cube)
    fill_value = cube.attrs.get("_FillValue")

    times = cube[dims.time].values
    records: list[tuple[pd.Timestamp, float, float, float]] = []

    for idx in range(cube.sizes[dims.time]):
        frame = cube.isel({dims.time: idx}).values
        cx, cy, cz = weighted_center_point(
            frame,
            xyz,
            landseamask,
            latitudeinfluence,
            fill_value,
            additionalmask=boundingmask,
            focus=focus,
        )

        t = times[idx]
        if isinstance(t, np.datetime64):
            timestamp = pd.Timestamp(t)
        else:
            try:
                timestamp = pd.Timestamp(t)
            except Exception:
                timestamp = cftime_to_datetime(t)

        records.append((timestamp, cx, cy, cz))

    df = pd.DataFrame(records, columns=["Time", "X", "Y", "Z"])
    df = df.dropna()
    return df

