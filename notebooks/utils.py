"""Helper functions used by the project notebooks (same idea as utils.py in the labs)."""
import glob

import geopandas as gpd
import numpy as np
import pandas as pd

# Column order of the daily GPS files (ReadMe_fr.txt: latitude BEFORE longitude, no header)
FCD_COLUMNS = ["device_id", "lat", "lon", "speed", "heading", "datetime", "link_id"]


def read_fcd_file(filename):
    """Read one daily file of floating car data.

    :param filename: path of the CSV file (one file per day, no header)
    :return: a pandas DataFrame with one row per GPS point
    """
    print(f"Reading file {filename}")
    df = pd.read_csv(filename, header=None, names=FCD_COLUMNS)
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df


def list_fcd_files(path):
    """Sorted list of the daily files matching the glob pattern `path`."""
    all_files = sorted(glob.glob(path))
    if not all_files:
        raise FileNotFoundError(f"No file matches {path!r}: check DATA_DIR.")
    return all_files


def haversine(lon_x, lat_x, lon_y, lat_y):
    """Great-circle distance in kilometres between two points given in degrees (as in TP4).

    Parameters
    ----------
    lon_x, lat_x : float or ndarray
        Longitude and latitude of the first point(s), in degrees.
    lon_y, lat_y : float or ndarray
        Longitude and latitude of the second point(s), in degrees.

    Returns
    -------
    dist : float or ndarray
        Distance(s) in kilometres.
    """
    R = 6371.0                 # Earth radius, km
    radians = np.pi / 180.0    # degrees -> radians

    lat_x = radians * lat_x
    lon_x = radians * lon_x
    lat_y = radians * lat_y
    lon_y = radians * lon_y

    dlon = lon_y - lon_x
    dlat = lat_y - lat_x
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_x) * np.cos(lat_y) * np.sin(dlon / 2.0) ** 2
    dist = R * 2 * np.arcsin(np.sqrt(a))

    return dist


def add_previous_point(df):
    """Add, for each point, the time (s), distance (km) and speed (km/h) since the previous
    point of the same vehicle. The first point of each vehicle gets NaN."""
    df = df.sort_values(["device_id", "datetime"]).reset_index(drop=True)
    previous = df.groupby("device_id")[["lat", "lon", "datetime"]].shift()
    df["dt_s"] = (df["datetime"] - previous["datetime"]).dt.total_seconds()
    df["dist_km"] = haversine(previous["lon"], previous["lat"], df["lon"], df["lat"])
    df["implied_speed"] = df["dist_km"] / (df["dt_s"] / 3600)
    return df


def clean_points(df, valid_links, max_speed=160, max_jump_speed=200, max_stop_s=120,
                 lat_range=(45.66, 45.83), lon_range=(4.74, 4.96)):
    """Apply the cleaning rules to one day of GPS points.

    GPS jumps are NOT removed: when the speed implied by two consecutive points of a device is above
    `max_jump_speed`, the device is considered as a NEW vehicle from that point on (a new trip).
    `vehicle_id` = device_id + trip number identifies these vehicles.

    :return: the cleaned DataFrame and a dict with the number of points left after each rule
             (plus `gps_jumps`, the number of new vehicles created by a jump)
    """
    counts = {"raw": len(df)}

    df = df.drop_duplicates(subset=["device_id", "datetime"])
    counts["after_duplicates"] = len(df)

    df = df[df["lat"].between(*lat_range) & df["lon"].between(*lon_range)]
    counts["after_bbox"] = len(df)

    df = df[df["link_id"].isin(valid_links)]
    counts["after_link_match"] = len(df)

    df = df[df["speed"] <= max_speed]
    counts["after_max_speed"] = len(df)

    # GPS jump: the device "teleports" -> the point is kept and starts a new vehicle (trip)
    df = add_previous_point(df)
    df["jump"] = df["implied_speed"] > max_jump_speed
    df["trip"] = df.groupby("device_id")["jump"].cumsum()
    df["vehicle_id"] = df["device_id"].astype(str) + "_" + df["trip"].astype(str)
    counts["gps_jumps"] = int(df["jump"].sum())

    # time since the vehicle last moved: a zero speed after 2 minutes of standstill = parked
    last_move = df["datetime"].where(df["speed"] > 0)
    last_move = last_move.groupby(df["vehicle_id"]).ffill()
    stopped_for = (df["datetime"] - last_move).dt.total_seconds()
    df = df[~(stopped_for > max_stop_s)].reset_index(drop=True)
    counts["after_long_stops"] = len(df)
    return df, counts


def load_road_network(path):
    """Read the Lyon road network shapefile with geopandas and keep the useful attributes,
    with simple names:

    road_type       1 = motorway ... 5 = local street   (FUNC_CLASS)
    speed_class     1 = fastest ... 8 = slowest         (SPEED_CAT)
    lanes           number of lanes                     (PHYS_LANES)
    one_way         1 if traffic goes in one direction only
    trucks_allowed  1 if trucks may use the segment
    length_m        length in metres, measured in Lambert-93 (EPSG:2154), not in degrees
    """
    roads = gpd.read_file(path)
    roads.columns = roads.columns.str.lower()
    roads["link_id"] = roads["link_id"].astype("int64")
    roads["road_type"] = roads["func_class"].astype(int)
    roads["speed_class"] = roads["speed_cat"].astype(int)
    roads["lanes"] = roads["phys_lanes"]
    roads["one_way"] = (roads["dir_travel"] != "B").astype(int)
    roads["trucks_allowed"] = (roads["ar_trucks"] == "Y").astype(int)
    roads["length_m"] = roads.to_crs(epsg=2154).length
    return roads[["link_id", "st_name", "road_type", "speed_class", "lanes", "one_way",
                  "trucks_allowed", "length_m", "geometry"]]


def add_segment_centres(roads):
    """Add the coordinates (km, Lambert-93) of the middle of each road segment: x_km, y_km."""
    centres = roads.to_crs(epsg=2154).geometry.centroid
    roads = roads.copy()
    roads["x_km"] = centres.x / 1000
    roads["y_km"] = centres.y / 1000
    return roads


def add_last_hour_features(df, cells, city, zones, k=1):
    """Add what was observed during hour h - k (k = forecast horizon, in hours).

    speed_last_hour, vehicles_last_hour            the same road segment (any number of vehicles)
    zone_speed_last_hour, zone_vehicles_last_hour  the zone of the segment (k-means zones, notebook 01)
    city_speed_last_hour, city_vehicles_last_hour  the whole city
    """
    df = df.copy()
    df["lag_ts"] = df["ts"] - pd.Timedelta(hours=k)

    segment = cells[["link_id", "ts", "mean_speed", "n_devices"]].rename(
        columns={"ts": "lag_ts", "mean_speed": "speed_last_hour", "n_devices": "vehicles_last_hour"})
    df = df.merge(segment, on=["link_id", "lag_ts"], how="left")

    zone = zones[["zone", "ts", "zone_mean_speed", "zone_devices"]].rename(
        columns={"ts": "lag_ts", "zone_mean_speed": "zone_speed_last_hour",
                 "zone_devices": "zone_vehicles_last_hour"})
    df = df.merge(zone, on=["zone", "lag_ts"], how="left")

    town = city[["ts", "net_mean_speed", "net_devices"]].rename(
        columns={"ts": "lag_ts", "net_mean_speed": "city_speed_last_hour",
                 "net_devices": "city_vehicles_last_hour"})
    df = df.merge(town, on="lag_ts", how="left")

    return df.drop(columns="lag_ts")
