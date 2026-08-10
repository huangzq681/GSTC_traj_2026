from __future__ import annotations

from datetime import timedelta
import numpy as np
import pandas as pd
from geographiclib.geodesic import Geodesic
from pyproj import Transformer
from scipy.interpolate import UnivariateSpline
from scipy.signal import savgol_filter

# 这个模块包含了对轨迹数据进行后处理的函数，包括平滑、插值、计算地理速度和统计分析等功能

# 计算平滑窗口的宽度，基于数据时间间隔和用户指定的半宽度
def calc_window_width(delta_time_data: pd.Timedelta, delta_time_kernel: pd.Timedelta) -> int:
    m = int(delta_time_kernel / delta_time_data) + 1
    return m

# 从插值后的数据中计算MSC（Mean Seasonal Cycle），通过按日分组并计算平均值来得到每一天的平均位置和速度
def get_msc_from_interpolated_data(data: pd.DataFrame) -> pd.DataFrame:
    '''
    计算MSC（Mean Seasonal Cycle），通过按日分组并计算平均值来得到每一天的平均位置和速度
    input: 包含时间、X、Y、Z、dXdt、dYdt、dZdt等列的DataFrame
    output: 包含每一天的平均位置和速度的DataFrame，列包括Time、X、Y、Z、dXdt、dYdt、dZdt、speed
    '''
    data_doy = data.copy()
    data_doy["Time"] = pd.to_datetime(data_doy["Time"]).dt.dayofyear

    grouped = (
        data_doy.groupby("Time", as_index=False)
        .agg(
            {
                "X": "mean",
                "Y": "mean",
                "Z": "mean",
                "dXdt": "mean",
                "dYdt": "mean",
                "dZdt": "mean",
                "speed": "mean",
            }
        )
        .sort_values("Time")
    )
    return grouped.iloc[:365].reset_index(drop=True)

# 使用Savitzky-Golay滤波器对轨迹数据进行平滑处理，窗口长度根据数据时间间隔和用户指定的半宽度自动计算
# def smooth(data: np.ndarray, window_length: int, polyorder: int = 3) -> np.ndarray:
#     '''
#     对数据进行平滑处理，使用Savitzky-Golay滤波器
#     input: 需要平滑的一维数据数组，窗口长度，和多项式阶数
#     output: 平滑后的数据数组
#     '''
#     if window_length % 2 == 0:
#         window_length += 1
#     min_window = polyorder + 2 + ((polyorder + 2) % 2 == 0)
#     window_length = max(window_length, int(min_window))
#     window_length = min(window_length, len(data) if len(data) % 2 == 1 else len(data) - 1)

#     data_smooth = savgol_filter(data, window_length=window_length, polyorder=polyorder, mode="interp")
#     if np.isnan(data_smooth).any():
#         raise ValueError("Smoothing failed: There are NaNs, please check your data.")
#     return data_smooth

def smooth(data: np.ndarray, window_length: int, polyorder: int = 3) -> np.ndarray:
    if window_length % 2 == 0:
        window_length += 1

    min_window = polyorder + 2 + ((polyorder + 2) % 2 == 0)
    window_length = max(window_length, int(min_window))
    window_length = min(window_length, len(data) if len(data) % 2 == 1 else len(data) - 1)

    pad = window_length // 2
    data_pad = np.pad(data, (pad,), mode="reflect")

    data_smooth = savgol_filter(data_pad, window_length=window_length, polyorder=polyorder)
    data_smooth = data_smooth[pad:-pad]

    return data_smooth

# 对轨迹数据进行平滑处理，窗口长度根据数据时间间隔和用户指定的半宽度自动计算，返回平滑后的DataFrame
# def smooth_trajectory(
#     data: pd.DataFrame,
#     window_half_width: pd.Timedelta = pd.Timedelta(days=14),
#     polyorder: int = 3,
# ) -> pd.DataFrame:
#     '''
#     对轨迹数据进行平滑处理，窗口长度根据数据时间间隔和用户指定的半宽度自动计算，返回平滑后的DataFrame
#     input: 包含时间、X、Y、Z等列的DataFrame，窗口半宽度和多项式阶数
#     output: 包含平滑后X、Y、Z等列的DataFrame
#     '''
#     out = data.copy()
#     times = pd.to_datetime(out["Time"])
#     delta_time_data = times.iloc[1] - times.iloc[0]
#     m = calc_window_width(delta_time_data, window_half_width)
#     window_length = 2 * m + 1

#     for column in out.columns:
#         if column == "Time":
#             continue
#         if not pd.api.types.is_numeric_dtype(out[column]):
#             continue
#         out[column] = smooth(out[column].to_numpy(), window_length=window_length, polyorder=polyorder)
#     return out

# 对轨迹数据进行平滑处理，窗口长度根据数据时间间隔和用户指定的半宽度自动计算，返回平滑后的DataFrame
def smooth_trajectory(
    data: pd.DataFrame,
    window_half_width: pd.Timedelta = pd.Timedelta(days=14),
    polyorder: int = 3,
) -> pd.DataFrame:
    '''
    对轨迹数据进行平滑处理（含边界climatology padding）
    '''
    out = data.copy()
    times = pd.to_datetime(out["Time"])

    delta_time_data = times.iloc[1] - times.iloc[0]
    m = calc_window_width(delta_time_data, window_half_width)
    window_length = 2 * m + 1

    # ====== 新增：padding ======
    pad_len = m  # 对应SG半窗口长度
    tmin = times.min()
    tmax = times.max()

    # 构造时间序列（按原时间步长）
    left_times = pd.date_range(
        end=tmin - delta_time_data,
        periods=pad_len,
        freq=delta_time_data
    )
    right_times = pd.date_range(
        start=tmax + delta_time_data,
        periods=pad_len,
        freq=delta_time_data
    )

    years = np.sort(times.dt.year.unique())
    left_years = years[:5]
    right_years = years[-5:]

    def climatology_fill(times_pad, years_sel):
        df = out[out["Time"].dt.year.isin(years_sel)].copy()
        df["doy"] = df["Time"].dt.dayofyear

        result = {"Time": times_pad}

        for col in out.columns:
            if col == "Time" or not pd.api.types.is_numeric_dtype(out[col]):
                continue

            vals = []
            for t in times_pad:
                doy = t.dayofyear

                ref = df[(df["doy"] >= doy - 2) & (df["doy"] <= doy + 2)]
                if len(ref) > 0:
                    vals.append(ref[col].mean())
                else:
                    vals.append(np.nan)

            result[col] = vals

        return pd.DataFrame(result)

    left_pad = climatology_fill(left_times, left_years)
    right_pad = climatology_fill(right_times, right_years)

    # 拼接
    out = pd.concat([left_pad, out, right_pad], ignore_index=True)
    times_all = pd.to_datetime(out["Time"])

    # ====== 原有 smoothing ======
    for column in out.columns:
        if column == "Time":
            continue
        if not pd.api.types.is_numeric_dtype(out[column]):
            continue

        out[column] = smooth(
            out[column].to_numpy(),
            window_length=window_length,
            polyorder=polyorder
        )

    # ====== 裁剪回原时间 ======
    out = out[(times_all >= tmin) & (times_all <= tmax)].copy()

    return out


# 对轨迹数据进行插值，使用三次样条插值方法，返回插值后的时间、位置和速度等信息
def interpolate(
    time_vector: pd.Series,
    var_vector: pd.Series,
    delta_t: pd.Timedelta = pd.Timedelta(days=1),
    msc: bool = False,
    s: float = 0.0,
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    '''
    对轨迹数据进行插值，使用三次样条插值方法，返回插值后的时间、位置和速度等信息
    input: 时间向量、变量向量、插值时间间隔、是否为MSC数据、平滑参数s
    output: 插值后的时间、位置和速度等信息，分别为时间索引、插值后的变量值和插值后的变量导数
    '''
    t = pd.to_datetime(time_vector)
    delta_t = pd.to_timedelta(delta_t)
    if delta_t != pd.Timedelta(days=1):
        raise ValueError(f"delta_t must be 1 day, got {delta_t}")

    x = t.astype("int64")

    spline = UnivariateSpline(x, np.asarray(var_vector, dtype=float), k=3, s=s)

    if msc:
        start_date = pd.Timestamp(2001, 1, 1)
        end_date = pd.Timestamp(2001, 12, 31)
    else:
        start_date = t.iloc[0]
        end_date = t.iloc[-1]

    time_interpolated = pd.date_range(start=start_date, end=end_date, freq="D")
    x_eval = time_interpolated.astype("int64")

    var_interpolated = spline(x_eval)
    var_derivative = spline.derivative(1)(x_eval) * pd.Timedelta(days=1).value
    return time_interpolated, var_interpolated, var_derivative

# 计算加权中心点时间序列，返回一个包含时间和对应中心点坐标的DataFrame
def interpolate_trajectory(
    df: pd.DataFrame,
    delta_t: pd.Timedelta = pd.Timedelta(days=1),
) -> pd.DataFrame:
    '''
    计算加权中心点时间序列，返回一个包含时间和对应中心点坐标的DataFrame
    input: 包含时间、X、Y、Z等列的DataFrame，插值时间间隔
    output: 包含插值后时间、X、Y、Z、dXdt、dYdt、dZdt、speed等列的DataFrame
    '''
    time_vector = pd.to_datetime(df["Time"]).dt.floor("D")

    time_i, x_i, dx = interpolate(time_vector, df["X"], delta_t=delta_t)
    _, y_i, dy = interpolate(time_vector, df["Y"], delta_t=delta_t)
    _, z_i, dz = interpolate(time_vector, df["Z"], delta_t=delta_t)

    speed = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)

    return pd.DataFrame(
        {
            "Time": time_i,
            "X": x_i,
            "Y": y_i,
            "Z": z_i,
            "dXdt": dx,
            "dYdt": dy,
            "dZdt": dz,
            "speed": speed,
        }
    )

# 计算轨迹数据的经纬度坐标，使用pyproj进行坐标转换，返回包含经纬度信息的DataFrame
def calc_lat_lon(
    data: pd.DataFrame,
    x_col: str = "X",
    y_col: str = "Y",
    z_col: str = "Z",
) -> pd.DataFrame:
    '''
    计算轨迹数据的经纬度坐标，使用pyproj进行坐标转换，返回包含经纬度信息的DataFrame
    input: 包含时间、X、Y、Z等列的DataFrame，X、Y、Z列的名称
    output: 包含经纬度信息的DataFrame
    '''
    out = data.copy()
    transformer = Transformer.from_crs(
        {"proj": "geocent", "ellps": "WGS84", "datum": "WGS84"},
        "EPSG:4326",
        always_xy=True,
    )
    lon, lat, _ = transformer.transform(out[x_col].to_numpy(), out[y_col].to_numpy(), out[z_col].to_numpy())
    out["Lat"] = lat
    out["Lon"] = lon
    return out

# 计算两个经纬度点之间的地理距离，使用Geodesic库进行计算，返回距离数组
def diffgeo(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    '''
    计算两个经纬度点之间的地理距离，使用Geodesic库进行计算，返回距离数组
    input: 纬度数组、经度数组
    output: 距离数组
    '''
    if len(lats) != len(lons):
        raise ValueError("Lat and Lon must have the same length")

    distances = np.empty(len(lats) - 1, dtype=float)
    for i in range(len(distances)):
        result = Geodesic.WGS84.Inverse(float(lats[i]), float(lons[i]), float(lats[i + 1]), float(lons[i + 1]))
        distances[i] = result["s12"] / 1000.0
    return distances

# 计算轨迹的地理速度，首先计算经纬度坐标，然后计算相邻点之间的地理距离，并除以时间间隔得到速度，返回包含地理速度信息的DataFrame
def get_geodesic_speed(data_input: pd.DataFrame, delta_t: pd.Timedelta = pd.Timedelta(days=1)) -> pd.DataFrame:
    '''
    计算轨迹的地理速度，首先计算经纬度坐标，然后计算相邻点之间的地理距离，并除以时间间隔得到速度，返回包含地理速度信息的DataFrame
    input: 包含时间、X、Y、Z等列的DataFrame，插值时间间隔
    output: 包含地理速度信息的DataFrame
    '''
    data = data_input.copy()
    if "Lat" not in data.columns or "Lon" not in data.columns:
        data = calc_lat_lon(data)

    dlat = diffgeo(data["Lat"].to_numpy(), data["Lon"].to_numpy())
    day_fraction = delta_t / pd.Timedelta(days=1)
    geospeed = dlat / day_fraction
    geospeed = np.append(geospeed, geospeed[-1])

    data["geospeed"] = geospeed
    return data

# 计算轨迹的统计信息，包括最大值、最小值、最大上升速度和最大下降速度等，返回包含统计信息的DataFrame
def _stats_record(subdf: pd.DataFrame, include_year: bool) -> dict[str, object]:
    '''
    计算轨迹的统计信息，包括最大值、最小值、最大上升速度和最大下降速度等，返回包含统计信息的DataFrame
    input: 包含时间、X、Y、Z等列的DataFrame，是否包含年份信息
    output: 包含统计信息的字典
    '''
    i_max_z = int(np.argmax(subdf["Z"].to_numpy()))
    first_half_mask = pd.to_datetime(subdf["Time"]).dt.month <= 6
    first_half_idx = np.flatnonzero(first_half_mask.to_numpy())
    if len(first_half_idx) > 0:
        i_min_z_local = int(np.argmin(subdf.loc[first_half_mask, "Z"].to_numpy()))
        i_min_z = int(first_half_idx[i_min_z_local])
    else:
        i_min_z = int(np.argmin(subdf["Z"].to_numpy()))
    
    # i_max_lat = int(np.argmax(subdf["Lat"].to_numpy()))
    # i_min_lat = int(np.argmin(subdf["Lat"].to_numpy()))
    i_max_zup = int(np.argmax(subdf["dZdt"].to_numpy()))
    i_max_zdown = int(np.argmin(subdf["dZdt"].to_numpy()))

    row: dict[str, object] = {
        "maxDateZ": subdf.iloc[i_max_z]["Time"],
        "maxValueX": subdf.iloc[i_max_z]["X"],
        "maxValueY": subdf.iloc[i_max_z]["Y"],
        "maxValueZ": subdf.iloc[i_max_z]["Z"],
        "minDateZ": subdf.iloc[i_min_z]["Time"],
        "minValueX": subdf.iloc[i_min_z]["X"],
        "minValueY": subdf.iloc[i_min_z]["Y"],
        "minValueZ": subdf.iloc[i_min_z]["Z"],
        # "maxDateLat": subdf.iloc[i_max_lat]["Time"],
        # "maxValueLon": subdf.iloc[i_max_lat]["Lon"],
        # "maxValueLat": subdf.iloc[i_max_lat]["Lat"],
        # "minDateLat": subdf.iloc[i_min_lat]["Time"],
        # "minValueLon": subdf.iloc[i_min_lat]["Lon"],
        # "minValueLat": subdf.iloc[i_min_lat]["Lat"],
        "maxUpSpeedDate": subdf.iloc[i_max_zup]["Time"],
        "maxUpSpeed": subdf.iloc[i_max_zup]["dZdt"],
        "maxUpSpeedX": subdf.iloc[i_max_zup]["X"],
        "maxUpSpeedY": subdf.iloc[i_max_zup]["Y"],
        "maxUpSpeedZ": subdf.iloc[i_max_zup]["Z"],
        # "maxUpSpeedLon": subdf.iloc[i_max_zup]["Lon"],
        # "maxUpSpeedLat": subdf.iloc[i_max_zup]["Lat"],
        "maxDownSpeedDate": subdf.iloc[i_max_zdown]["Time"],
        "maxDownSpeed": subdf.iloc[i_max_zdown]["dZdt"],
        "maxDownSpeedX": subdf.iloc[i_max_zdown]["X"],
        "maxDownSpeedY": subdf.iloc[i_max_zdown]["Y"],
        "maxDownSpeedZ": subdf.iloc[i_max_zdown]["Z"],
        # "maxDownSpeedLon": subdf.iloc[i_max_zdown]["Lon"],
        # "maxDownSpeedLat": subdf.iloc[i_max_zdown]["Lat"],
    }

    if include_year:
        row = {"Year": int(subdf.iloc[0]["Year"]), **row}

    return row

# 计算轨迹的统计信息，包括最大值、最小值、最大上升速度和最大下降速度等，返回包含统计信息的DataFrame
def get_stats_trajectory(df: pd.DataFrame) -> pd.DataFrame:
    '''
    计算轨迹的统计信息，包括最大值、最小值、最大上升速度和最大下降速度等，返回包含统计信息的DataFrame
    '''
    data = df.copy()
    data["Time"] = pd.to_datetime(data["Time"])
    data["Year"] = data["Time"].dt.year

    records = []
    for _, subdf in data.groupby("Year"):
        records.append(_stats_record(subdf.reset_index(drop=True), include_year=True))

    return pd.DataFrame(records)

# 计算MSC的统计信息，包括最大值、最小值、最大上升速度和最大下降速度等，返回包含统计信息的DataFrame
def get_stats_msc(df: pd.DataFrame) -> pd.DataFrame:
    '''
    计算MSC的统计信息，包括最大值、最小值、最大上升速度和最大下降速度等，返回包含统计信息的DataFrame
    '''
    data = df.copy()
    data["Time"] = pd.to_datetime(data["Time"])
    record = _stats_record(data.reset_index(drop=True), include_year=False)
    return pd.DataFrame([record])
