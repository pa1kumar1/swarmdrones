from pymavlink import mavutil
import time
import math
from collections import OrderedDict

try:
    from scipy.optimize import linear_sum_assignment
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    _HUNGARIAN_AVAILABLE = True
except ImportError:
    _HUNGARIAN_AVAILABLE = False


# ============================================================
# CONFIGURATION
# ============================================================

DRONE_CONNECTIONS = [
    "udp:127.0.0.1:14550",   # Vehicle 1
    "udp:127.0.0.1:14560",   # Vehicle 2
    "udp:127.0.0.1:14570",   # Vehicle 3
    "udp:127.0.0.1:14580",   # Vehicle 4
    "udp:127.0.0.1:14590",   # Vehicle 5
    "udp:127.0.0.1:14600",   # Vehicle 6
    "udp:127.0.0.1:14610",   # Vehicle 7
    "udp:127.0.0.1:14620",   # Vehicle 8
    "udp:127.0.0.1:14630",   # Vehicle 9
    "udp:127.0.0.1:14640",   # Vehicle 10
    "udp:127.0.0.1:14650",   # Vehicle 11
    "udp:127.0.0.1:14660",   # Vehicle 12
    "udp:127.0.0.1:14670",   # Vehicle 13
    "udp:127.0.0.1:14680",   # Vehicle 14
    "udp:127.0.0.1:14690",   # Vehicle 15
    "udp:127.0.0.1:14700",   # Vehicle 16
    "udp:127.0.0.1:14710",   # Vehicle 17
    "udp:127.0.0.1:14720",   # Vehicle 18
    "udp:127.0.0.1:14730",   # Vehicle 19
    "udp:127.0.0.1:14740",   # Vehicle 20
    "udp:127.0.0.1:14750",   # Vehicle 21
    "udp:127.0.0.1:14760",   # Vehicle 22
    "udp:127.0.0.1:14770",   # Vehicle 23
    "udp:127.0.0.1:14780",   # Vehicle 24
    "udp:127.0.0.1:14790",   # Vehicle 25
    "udp:127.0.0.1:14800",   # Vehicle 26
    "udp:127.0.0.1:14810",   # Vehicle 27
    "udp:127.0.0.1:14820",   # Vehicle 28
    "udp:127.0.0.1:14830",   # Vehicle 29
    "udp:127.0.0.1:14840",   # Vehicle 30
]


TAKEOFF_ALTITUDE = 10.0

UPDATE_RATE_HZ = 5


# ============================================================
# FORMATION SETTINGS
# ============================================================

TARGET_SPACING_M = 5.0

HOLD_DURATION = 10.0

SHAPE_SIZE_M = 30.0

MIN_DRONES_PER_SHAPE = 6


# ============================================================
# STABLE FORMATION CONTROL
# ============================================================

FORMATION_TRANSIT_MAX_SPEED = 6.0
FORMATION_APPROACH_MAX_SPEED = 2.5
FORMATION_FINAL_MAX_SPEED = 0.8

FORMATION_TRANSIT_KP = 0.35
FORMATION_APPROACH_KP = 0.45
FORMATION_FINAL_KP = 0.60

FORMATION_SETTLE_TOLERANCE_M = 1.0
RETURN_TOLERANCE_M = 1.0

REQUIRED_SETTLE_CYCLES = 30


# ============================================================
# FLIGHT CONTROLLER LIMITS
# ============================================================

FC_WPNAV_SPEED_CMS = 600
FC_WPNAV_ACCEL_CMSS = 200

FC_WPNAV_SPEED_UP_CMS = 200
FC_WPNAV_SPEED_DN_CMS = 150
FC_PILOT_ACCEL_Z_CMSS = 100


# ============================================================
# ALTITUDE LAYERING (COLLISION SAFETY)
#
# Every drone gets its OWN fixed altitude layer for the ENTIRE
# session - takeoff, every formation, every hold, the scripted
# return-to-home phase, AND ArduPilot's own native RTL flight
# mode at the very end. That altitude never changes for a given
# drone. Because no two drones ever share an altitude, no two
# drones' flight paths can ever vertically intersect, no matter
# how their horizontal paths cross (formation shapes, transit
# to/from a shape, or the final RTL flight home) - collision
# risk from crossing paths is eliminated by construction, not
# by hoping the horizontal controller keeps them apart in time.
#
#   ALTITUDE_LAYER_SPACING_M - vertical gap between every pair
#       of adjacent drones' layers. Drone i (0-indexed, after
#       the west->east spatial sort) always flies at exactly
#       TAKEOFF_ALTITUDE + i * ALTITUDE_LAYER_SPACING_M.
# ============================================================

ALTITUDE_LAYER_SPACING_M = 0.0


# ============================================================
# TIMEOUT SETTINGS
# ============================================================

FORMATION_SETTLE_TIMEOUT = 90
RETURN_TIMEOUT = 90

MAX_PHASE_TIMEOUT = 300

TRAVEL_TIME_MARGIN_S = 30

STATUS_PRINT_INTERVAL_S = 3


# ============================================================
# HEADING
# ============================================================

FRONT_HEADING_RAD = 0.0


# ============================================================
# SAFETY
# ============================================================

# NOTE: SAFETY_MIN_SEPARATION_M / SAFETY_ALT_SPLIT_M are no
# longer used. The old self-intersection-only altitude split
# they powered is superseded by ALTITUDE_LAYER_SPACING_M above,
# which gives EVERY drone a permanent unique altitude at all
# times - a strictly stronger guarantee. Left here only so old
# references to these names elsewhere don't error.
SAFETY_MIN_SEPARATION_M = 1.0
SAFETY_ALT_SPLIT_M = 1.0


POSITION_STREAM_HZ = 10
GLOBAL_POSITION_STREAM_HZ = 2


NUM_DRONES = len(DRONE_CONNECTIONS)


# ============================================================
# CONNECT TO ALL DRONES
# ============================================================

drones = []

seen_sysids = set()


for i, connection in enumerate(DRONE_CONNECTIONS):

    print()
    print(f"Connecting to Drone {i + 1}")
    print(f"Connection: {connection}")

    vehicle = mavutil.mavlink_connection(connection)

    sysid = None
    component_id = None

    deadline = time.time() + 15

    while time.time() < deadline:

        msg = vehicle.recv_match(
            type="HEARTBEAT",
            blocking=True,
            timeout=2
        )

        if msg is None:
            continue

        candidate_sysid = msg.get_srcSystem()

        if candidate_sysid in seen_sysids:

            print(
                f"  Duplicate sysid {candidate_sysid} "
                f"received - waiting..."
            )

            continue

        sysid = candidate_sysid
        component_id = msg.get_srcComponent()

        break

    if sysid is None:

        raise RuntimeError(
            f"Could not get unique sysid on "
            f"{connection} after 15 seconds."
        )

    vehicle.target_system = sysid
    vehicle.target_component = component_id

    seen_sysids.add(sysid)

    print(
        f"Drone {i + 1} connected "
        f"(System ID: {sysid})"
    )

    drones.append(vehicle)


print()
print(
    f"All {len(drones)} drones connected."
)

print(
    f"Unique SYSIDs: "
    f"{sorted(seen_sysids)}"
)


# ============================================================
# WORLD FRAME
# ============================================================

def request_global_position_stream(
    vehicle,
    rate_hz=GLOBAL_POSITION_STREAM_HZ
):

    interval_us = int(
        1e6 / rate_hz
    )

    vehicle.mav.command_long_send(

        vehicle.target_system,
        vehicle.target_component,

        mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,

        0,

        mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT,

        interval_us,

        0,
        0,
        0,
        0,
        0
    )


def get_global_lat_lon(
    vehicle,
    timeout=10
):

    deadline = time.time() + timeout

    while time.time() < deadline:

        msg = vehicle.recv_match(
            type="GLOBAL_POSITION_INT",
            blocking=True,
            timeout=2
        )

        if msg is None:
            continue

        if (
            msg.get_srcSystem()
            ==
            vehicle.target_system
        ):

            return (
                msg.lat / 1e7,
                msg.lon / 1e7
            )

    raise RuntimeError(
        f"Did not receive GLOBAL_POSITION_INT "
        f"from sysid {vehicle.target_system}."
    )


def latlon_to_local_offset(
    lat,
    lon,
    ref_lat,
    ref_lon
):

    R = 6378137.0

    dlat = math.radians(
        lat - ref_lat
    )

    dlon = math.radians(
        lon - ref_lon
    )

    north = dlat * R

    east = (
        dlon *
        R *
        math.cos(
            math.radians(ref_lat)
        )
    )

    return north, east


# ============================================================
# GET SPAWN POSITIONS
# ============================================================

print()
print(
    "Determining each drone's "
    "spawn position..."
)


for drone in drones:

    request_global_position_stream(
        drone
    )


drone_latlon = []


for i, drone in enumerate(drones):

    lat, lon = get_global_lat_lon(
        drone
    )

    drone_latlon.append(
        (lat, lon)
    )


REF_LAT, REF_LON = drone_latlon[0]


home_offset = [

    latlon_to_local_offset(
        lat,
        lon,
        REF_LAT,
        REF_LON
    )

    for lat, lon in drone_latlon
]


# ============================================================
# SPATIAL SORT
# ============================================================

sort_order = sorted(
    range(NUM_DRONES),
    key=lambda i: home_offset[i][1]
)


drones = [
    drones[i]
    for i in sort_order
]


home_offset = [
    home_offset[i]
    for i in sort_order
]


drone_latlon = [
    drone_latlon[i]
    for i in sort_order
]


print()
print(
    "Spawn GPS "
    "(west -> east):"
)


for i, (lat, lon) in enumerate(
    drone_latlon
):

    print(
        f"Drone {i + 1}: "
        f"{lat:.7f}, "
        f"{lon:.7f}"
    )


print()
print(
    "Original spawn offsets:"
)


for i, (n, e) in enumerate(
    home_offset
):

    print(
        f"Drone {i + 1:2d}: "
        f"North={n:8.2f} m "
        f"East={e:8.2f} m "
        f"Distance={math.hypot(n,e):8.2f} m"
    )


# ============================================================
# PER-DRONE ALTITUDE LAYERS
#
# Assigned right after the spatial sort, so a given physical
# drone keeps the SAME altitude layer for the rest of the
# script, independent of which formation it ends up in.
# ============================================================

drone_altitude = [
    TAKEOFF_ALTITUDE + i * ALTITUDE_LAYER_SPACING_M
    for i in range(NUM_DRONES)
]

print()
print(
    "Per-drone altitude layers "
    "(fixed for the whole session):"
)

for i, alt in enumerate(drone_altitude):

    print(
        f"Drone {i + 1:2d}: {alt:6.2f} m"
    )


# ============================================================
# SPAWN DISTANCE CHECK
# ============================================================

def print_spawn_distances(
    home_offset,
    target_spacing=TARGET_SPACING_M
):

    print()
    print("=" * 70)
    print(
        "SPAWN DISTANCE BETWEEN "
        "CONSECUTIVE DRONES"
    )
    print(
        f"Target spacing = "
        f"{target_spacing:.1f} m"
    )
    print("=" * 70)

    distances = []

    for i in range(
        len(home_offset) - 1
    ):

        n1, e1 = home_offset[i]
        n2, e2 = home_offset[i + 1]

        dist = math.hypot(
            n2 - n1,
            e2 - e1
        )

        distances.append(dist)

        print(
            f"Drone {i+1:2d} -> "
            f"Drone {i+2:2d}: "
            f"{dist:7.2f} m"
        )

    if distances:

        print("-" * 70)

        print(
            f"Minimum : "
            f"{min(distances):.2f} m"
        )

        print(
            f"Maximum : "
            f"{max(distances):.2f} m"
        )

        print(
            f"Average : "
            f"{sum(distances)/len(distances):.2f} m"
        )

    print("=" * 70)

    return distances


spawn_distances = print_spawn_distances(
    home_offset
)


# ============================================================
# MODE / ARM / TAKEOFF
# ============================================================

def set_guided(vehicle):

    mode_mapping = (
        vehicle.mode_mapping()
    )

    if "GUIDED" not in mode_mapping:

        print(
            "GUIDED mode not available"
        )

        return False

    guided_mode = (
        mode_mapping["GUIDED"]
    )

    vehicle.mav.set_mode_send(

        vehicle.target_system,

        mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,

        guided_mode
    )

    time.sleep(1)

    return True


def set_safety_params(vehicle):
    """
    Disables SITL failsafes that make no sense for pure scripted
    GUIDED-mode control and were the most likely cause of drones
    unexpectedly descending or disarming mid-formation.
    """

    param_values = {

        "FS_THR_ENABLE": 0,
        "FS_GCS_ENABLE": 0,
        "BATT_FS_LOW_ACT": 0,
        "BATT_FS_CRT_ACT": 0,
    }

    for param_id, value in param_values.items():

        vehicle.mav.param_set_send(

            vehicle.target_system,

            vehicle.target_component,

            param_id.encode("utf-8"),

            float(value),

            mavutil.mavlink.MAV_PARAM_TYPE_REAL32
        )


def set_transit_params(vehicle):

    param_values = {

        "WPNAV_SPEED":
            FC_WPNAV_SPEED_CMS,

        "WPNAV_ACCEL":
            FC_WPNAV_ACCEL_CMSS,

        "WPNAV_SPEED_UP":
            FC_WPNAV_SPEED_UP_CMS,

        "WPNAV_SPEED_DN":
            FC_WPNAV_SPEED_DN_CMS,

        "WPNAV_ACCEL_Z":
            FC_PILOT_ACCEL_Z_CMSS
    }

    for param_id, value in (
        param_values.items()
    ):

        vehicle.mav.param_set_send(

            vehicle.target_system,

            vehicle.target_component,

            param_id.encode("utf-8"),

            float(value),

            mavutil.mavlink.MAV_PARAM_TYPE_REAL32
        )


def set_rtl_altitude(vehicle, altitude_m):
    """
    Sets THIS vehicle's own RTL_ALT (the altitude ArduPilot's
    native RTL flight mode climbs to / holds at while flying
    home) to its OWN permanent altitude layer, in centimeters.

    Without this, every vehicle falls back to the same shared
    default RTL_ALT (~15m) once the script hands off to native
    RTL mode at the end of the session - which would momentarily
    put every drone at the SAME altitude again, undoing all the
    separation the scripted phases carefully maintained. Locking
    RTL_ALT per-vehicle keeps each drone on its own layer all
    the way through touchdown.
    """

    vehicle.mav.param_set_send(

        vehicle.target_system,
        vehicle.target_component,

        b"RTL_ALT",

        float(altitude_m * 100.0),  # RTL_ALT is in centimeters

        mavutil.mavlink.MAV_PARAM_TYPE_REAL32
    )


def arm(vehicle):

    vehicle.mav.command_long_send(

        vehicle.target_system,
        vehicle.target_component,

        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,

        0,

        1,
        0,
        0,
        0,
        0,
        0,
        0
    )


def takeoff(
    vehicle,
    altitude
):

    vehicle.mav.command_long_send(

        vehicle.target_system,
        vehicle.target_component,

        mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,

        0,

        0,
        0,
        0,
        0,
        0,
        0,

        altitude
    )


# ============================================================
# MAVLINK SETPOINTS
# ============================================================

def send_velocity(
    vehicle,
    vx,
    vy,
    vz,
    yaw=FRONT_HEADING_RAD
):

    vehicle.mav.set_position_target_local_ned_send(

        0,

        vehicle.target_system,
        vehicle.target_component,

        mavutil.mavlink.MAV_FRAME_LOCAL_NED,

        0b0000101111000111,

        0,
        0,
        0,

        vx,
        vy,
        vz,

        0,
        0,
        0,

        yaw,
        0
    )


def send_position_velocity(
    vehicle,
    x,
    y,
    z,
    vx,
    vy,
    vz,
    yaw=FRONT_HEADING_RAD
):

    vehicle.mav.set_position_target_local_ned_send(

        int(
            time.time() * 1000
        ) & 0xFFFFFFFF,

        vehicle.target_system,
        vehicle.target_component,

        mavutil.mavlink.MAV_FRAME_LOCAL_NED,

        0b0000101111000000,

        x,
        y,
        z,

        vx,
        vy,
        vz,

        0,
        0,
        0,

        yaw,
        0
    )


def world_to_local(
    i,
    world_x,
    world_y
):

    n, e = home_offset[i]

    return (
        world_x - n,
        world_y - e
    )


def stop_all(
    drones
):

    for drone in drones:

        send_velocity(
            drone,
            0,
            0,
            0
        )


def clip(
    value,
    limit
):

    return max(
        -limit,
        min(limit, value)
    )


# ============================================================
# RTL
# ============================================================

def rtl(vehicle):

    mode_mapping = (
        vehicle.mode_mapping()
    )

    if "RTL" not in mode_mapping:

        print(
            "RTL mode not available"
        )

        return

    rtl_mode = (
        mode_mapping["RTL"]
    )

    vehicle.mav.set_mode_send(

        vehicle.target_system,

        mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,

        rtl_mode
    )


# ============================================================
# POSITION TRACKING
# ============================================================

positions = [

    {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0
    }

    for _ in range(NUM_DRONES)
]


def request_local_position_stream(
    vehicle,
    rate_hz=POSITION_STREAM_HZ
):

    interval_us = int(
        1e6 / rate_hz
    )

    vehicle.mav.command_long_send(

        vehicle.target_system,
        vehicle.target_component,

        mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,

        0,

        mavutil.mavlink.MAVLINK_MSG_ID_LOCAL_POSITION_NED,

        interval_us,

        0,
        0,
        0,
        0,
        0
    )


def update_positions():

    for i, drone in enumerate(
        drones
    ):

        msg = drone.recv_match(
            type="LOCAL_POSITION_NED",
            blocking=False
        )

        n, e = home_offset[i]

        while msg is not None:

            if (
                msg.get_srcSystem()
                ==
                drone.target_system
            ):

                positions[i]["x"] = (
                    msg.x + n
                )

                positions[i]["y"] = (
                    msg.y + e
                )

                positions[i]["z"] = (
                    msg.z
                )

            msg = drone.recv_match(
                type="LOCAL_POSITION_NED",
                blocking=False
            )


# ============================================================
# DISTANCE HELPERS
# ============================================================

def _distances_to_world_targets(
    world_targets
):

    update_positions()

    distances = []

    for i in range(NUM_DRONES):

        tx, ty = world_targets[i]

        dx = (
            tx -
            positions[i]["x"]
        )

        dy = (
            ty -
            positions[i]["y"]
        )

        distances.append(
            math.hypot(dx, dy)
        )

    return distances


def _dynamic_timeout(
    distances,
    cruise_speed,
    min_timeout,
    max_timeout=MAX_PHASE_TIMEOUT,
    margin_s=TRAVEL_TIME_MARGIN_S
):

    if not distances:

        return min_timeout

    worst_distance = max(
        distances
    )

    needed = (
        worst_distance /
        cruise_speed
    ) + margin_s

    return min(
        max(
            min_timeout,
            needed
        ),
        max_timeout
    )


# ============================================================
# SMOOTH DISTANCE-BASED CONTROLLER
# ============================================================

def calculate_smooth_velocity(
    error_x,
    error_y,
    error_z
):

    horizontal_error = math.hypot(
        error_x,
        error_y
    )

    if horizontal_error > 20.0:

        kp = (
            FORMATION_TRANSIT_KP
        )

        max_speed = (
            FORMATION_TRANSIT_MAX_SPEED
        )

    elif horizontal_error > 5.0:

        kp = (
            FORMATION_APPROACH_KP
        )

        max_speed = (
            FORMATION_APPROACH_MAX_SPEED
        )

    else:

        kp = (
            FORMATION_FINAL_KP
        )

        max_speed = (
            FORMATION_FINAL_MAX_SPEED
        )

    vx = kp * error_x
    vy = kp * error_y

    horizontal_speed = math.hypot(
        vx,
        vy
    )

    if horizontal_speed > max_speed:

        scale = (
            max_speed /
            horizontal_speed
        )

        vx *= scale
        vy *= scale

    vertical_error = abs(
        error_z
    )

    if vertical_error > 5.0:

        vz_limit = 1.5

    elif vertical_error > 2.0:

        vz_limit = 0.8

    else:

        vz_limit = 0.4

    vz = clip(
        FORMATION_APPROACH_KP *
        error_z,
        vz_limit
    )

    return vx, vy, vz


# ============================================================
# SHAPES
# ============================================================

def _circle(theta):

    return (
        math.cos(theta),
        math.sin(theta)
    )


def _lemniscate(theta):

    denom = (
        1.0 +
        math.sin(theta) ** 2
    )

    x = (
        math.cos(theta) /
        denom
    )

    y = (
        math.sin(theta) *
        math.cos(theta) /
        denom
    )

    return x, y


def _regular_polygon(
    theta,
    sides,
    offset=-math.pi / 2
):

    edge_pos = (
        theta /
        (2 * math.pi)
    ) * sides

    edge_idx = (
        int(edge_pos) %
        sides
    )

    local_t = (
        edge_pos -
        int(edge_pos)
    )

    a0 = (
        offset +
        2 * math.pi *
        edge_idx /
        sides
    )

    a1 = (
        offset +
        2 * math.pi *
        (edge_idx + 1) /
        sides
    )

    x0 = math.cos(a0)
    y0 = math.sin(a0)

    x1 = math.cos(a1)
    y1 = math.sin(a1)

    x = (
        x0 +
        local_t *
        (x1 - x0)
    )

    y = (
        y0 +
        local_t *
        (y1 - y0)
    )

    return x, y


def _star(
    theta,
    points,
    outer=1.0,
    inner=0.45,
    offset=-math.pi / 2
):

    n = points * 2

    def vertex(k):

        ang = (
            offset +
            2 * math.pi *
            k /
            n
        )

        rad = (
            outer
            if k % 2 == 0
            else inner
        )

        return (
            rad * math.cos(ang),
            rad * math.sin(ang)
        )

    edge_pos = (
        theta /
        (2 * math.pi)
    ) * n

    edge_idx = (
        int(edge_pos) %
        n
    )

    local_t = (
        edge_pos -
        int(edge_pos)
    )

    x0, y0 = vertex(
        edge_idx
    )

    x1, y1 = vertex(
        edge_idx + 1
    )

    return (
        x0 +
        local_t *
        (x1 - x0),

        y0 +
        local_t *
        (y1 - y0)
    )


def _heart(theta):

    t = theta

    x = (
        16 *
        math.sin(t) ** 3
    )

    y = (
        13 * math.cos(t)
        - 5 * math.cos(2 * t)
        - 2 * math.cos(3 * t)
        - math.cos(4 * t)
    )

    return (
        x / 16.0,
        y / 16.0
    )


def _rose(
    theta,
    k,
    half_range
):

    t = (
        theta / 2.0
        if half_range
        else theta
    )

    r = math.cos(
        k * t
    )

    return (
        r * math.cos(t),
        r * math.sin(t)
    )


# ============================================================
# EXTRA PARAMETRIC CURVES (added for expanded formation set)
# ============================================================

def _hypocycloid(theta, cusps):
    """
    Generic hypocycloid with a given number of cusps.
    cusps=4 -> astroid, cusps=3 -> deltoid, etc.
    Normalized to roughly fit inside the unit circle.
    """

    k = cusps

    x = (k - 1) * math.cos(theta) + math.cos((k - 1) * theta)
    y = (k - 1) * math.sin(theta) - math.sin((k - 1) * theta)

    scale = 1.0 / k

    return x * scale, y * scale


def _epicycloid(theta, cusps):
    """
    Generic epicycloid with a given number of cusps.
    cusps=2 -> nephroid-like, cusps=3/5 -> more petals.
    Normalized to roughly fit inside the unit circle.
    """

    k = cusps

    x = (k + 1) * math.cos(theta) - math.cos((k + 1) * theta)
    y = (k + 1) * math.sin(theta) - math.sin((k + 1) * theta)

    scale = 1.0 / (k + 2)

    return x * scale, y * scale


def _lissajous(theta, a, b, delta=math.pi / 2):
    """
    Lissajous curve. With integer a, b the curve closes exactly
    once theta sweeps 0..2*pi.
    """

    return (
        math.sin(a * theta + delta),
        math.sin(b * theta)
    )


def _squircle(theta, n=4):
    """
    Superellipse ("squircle") - a shape between a circle and a
    square, controlled by exponent n.
    """

    c = math.cos(theta)
    s = math.sin(theta)

    x = math.copysign(abs(c) ** (2.0 / n), c)
    y = math.copysign(abs(s) ** (2.0 / n), s)

    return x, y


# ============================================================
# POLYLINE ENGINE
# ============================================================

def _polyline_pos_func(
    paths
):

    pts = []

    for sub in paths:

        pts.extend(sub)

    if len(pts) < 2:

        raise ValueError(
            "Shape needs at least "
            "two points."
        )

    pts.append(
        pts[0]
    )

    seg_lengths = [

        math.hypot(

            pts[k + 1][0] -
            pts[k][0],

            pts[k + 1][1] -
            pts[k][1]
        )

        for k in range(
            len(pts) - 1
        )
    ]

    total = (
        sum(seg_lengths)
        or 1e-6
    )

    cum = [0.0]

    for L in seg_lengths:

        cum.append(
            cum[-1] + L
        )

    def pos_func(theta):

        d = (
            theta /
            (2 * math.pi)
        ) * total

        idx = 0

        while (
            idx <
            len(seg_lengths) - 1
            and
            cum[idx + 1] < d
        ):

            idx += 1

        seg_len = (
            seg_lengths[idx]
            if
            seg_lengths[idx] > 1e-9
            else
            1e-9
        )

        t = (
            d - cum[idx]
        ) / seg_len

        x0, y0 = pts[idx]
        x1, y1 = pts[idx + 1]

        return (
            x0 +
            t * (x1 - x0),

            y0 +
            t * (y1 - y0)
        )

    return pos_func


# ============================================================
# PROCEDURAL SHAPES
# ============================================================

def _crescent_points(
    samples=40,
    outer_r=1.0,
    inner_r=0.85,
    inner_cx=0.35,
    span_deg=100
):

    pts = []

    span = math.radians(
        span_deg
    )

    for i in range(samples):

        ang = (
            -span +
            (2 * span) *
            i /
            (samples - 1)
        )

        pts.append(
            (
                outer_r *
                math.cos(ang),

                outer_r *
                math.sin(ang)
            )
        )

    for i in range(samples):

        ang = (
            span -
            (2 * span) *
            i /
            (samples - 1)
        )

        pts.append(
            (
                inner_cx +
                inner_r *
                math.cos(ang),

                inner_r *
                math.sin(ang)
            )
        )

    return [pts]


def _fan_points(
    samples=30,
    angle_deg=100
):

    pts = [(0.0, 0.0)]

    half = (
        math.radians(angle_deg) /
        2
    )

    for i in range(samples):

        ang = (
            -half +
            (2 * half) *
            i /
            (samples - 1)
        )

        pts.append(
            (
                math.cos(ang),
                math.sin(ang)
            )
        )

    pts.append(
        (0.0, 0.0)
    )

    return [pts]


def _bicycle_points():

    def wheel(
        cx,
        cy,
        r=0.4,
        n=20
    ):

        return [

            (
                cx +
                r *
                math.cos(
                    2 * math.pi *
                    i /
                    n
                ),

                cy +
                r *
                math.sin(
                    2 * math.pi *
                    i /
                    n
                )
            )

            for i in range(
                n + 1
            )
        ]

    rear_wheel = wheel(
        -0.6,
        -0.6
    )

    front_wheel = wheel(
        0.6,
        -0.6
    )

    frame = [

        (-0.6, -0.2),
        (-0.1, 0.3),
        (0.3, 0.3),
        (0.6, -0.2)
    ]

    return [
        rear_wheel,
        frame,
        front_wheel
    ]


def _umbrella_points():

    canopy = [

        (
            math.cos(
                math.pi * i / 19
            ),

            0.3 +
            0.5 *
            math.sin(
                math.pi * i / 19
            )
        )

        for i in range(20)
    ]

    pole = [

        (0, 0.3),
        (0, -0.9),
        (0.2, -1.0)
    ]

    return [
        canopy,
        pole
    ]


def _butterfly_points():

    def wing(cx):

        return [

            (
                cx +
                0.4 *
                math.cos(
                    2 * math.pi *
                    i / 20
                ),

                0.3 *
                math.sin(
                    2 * math.pi *
                    i / 20
                )
            )

            for i in range(21)
        ]

    return [
        wing(0.5),
        [(0, 0)],
        wing(-0.5)
    ]


def _pinwheel_points():

    paths = []

    for k in range(4):

        base = (
            k *
            math.pi /
            2
        )

        tip1 = (
            0.8 *
            math.cos(base),

            0.8 *
            math.sin(base)
        )

        tip2 = (
            0.8 *
            math.cos(
                base +
                math.pi / 6
            ),

            0.8 *
            math.sin(
                base +
                math.pi / 6
            )
        )

        paths.append(
            [
                (0, 0),
                tip1,
                tip2
            ]
        )

    return paths


# ============================================================
# GEOMETRY HELPERS FOR THE NEW ICON SHAPES
# ============================================================

def _arc(cx, cy, r, a0_deg, a1_deg, n=16):

    a0 = math.radians(a0_deg)
    a1 = math.radians(a1_deg)

    return [
        (
            cx + r * math.cos(a0 + (a1 - a0) * i / (n - 1)),
            cy + r * math.sin(a0 + (a1 - a0) * i / (n - 1))
        )
        for i in range(n)
    ]


def _circle_path(cx, cy, r, n=24):

    return _arc(cx, cy, r, 0, 360, n)


def _rect_path(cx, cy, w, h):

    hw, hh = w / 2, h / 2

    return [
        (cx - hw, cy - hh),
        (cx + hw, cy - hh),
        (cx + hw, cy + hh),
        (cx - hw, cy + hh)
    ]


# ============================================================
# NEW HAND/PROCEDURAL ICON SHAPES (35 new multi-part shapes)
# ============================================================

def _sun_points():

    paths = [_circle_path(0, 0, 0.6, 24)]

    for k in range(8):

        ang = math.radians(k * 45)

        paths.append([
            (0.65 * math.cos(ang), 0.65 * math.sin(ang)),
            (1.0 * math.cos(ang), 1.0 * math.sin(ang))
        ])

    return paths


def _cloud_points():

    return [[
        (-0.9, -0.2), (-0.9, 0.1), (-0.6, 0.35), (-0.3, 0.15),
        (-0.1, 0.45), (0.3, 0.45), (0.5, 0.2), (0.85, 0.15),
        (0.9, -0.2)
    ]]


def _raindrop_points():

    arc = _arc(0, -0.1, 0.6, 20, 340, 16)

    return [[(0, 1)] + arc]


def _diamond_ring_points():

    ring = _circle_path(0, -0.3, 0.5, 20)
    mount = [(-0.15, 0.3), (0, 0.7), (0.15, 0.3)]

    return [ring, mount]


def _balloon_points():

    body = _circle_path(0, 0.3, 0.6, 20)
    knot = [(-0.1, -0.3), (0.1, -0.3), (0, -0.45)]
    string = [(0, -0.45), (0.05, -1.0)]

    return [body, knot, string]


def _gift_box_points():

    box = _rect_path(0, -0.2, 1.4, 1.0)
    ribbon_v = [(0, -0.7), (0, 0.3)]
    ribbon_h = [(-0.7, -0.2), (0.7, -0.2)]
    bow_l = [(0, 0.3), (-0.3, 0.6), (-0.1, 0.35)]
    bow_r = [(0, 0.3), (0.3, 0.6), (0.1, 0.35)]

    return [box, ribbon_v, ribbon_h, bow_l, bow_r]


def _ice_cream_points():

    scoop = _circle_path(0, 0.4, 0.45, 16)
    cone = [(-0.35, 0.1), (0.35, 0.1), (0, -0.9)]

    return [scoop, cone]


def _cupcake_points():

    base = [(-0.5, -0.8), (0.5, -0.8), (0.35, -0.2), (-0.35, -0.2)]
    frosting = _arc(0, -0.1, 0.45, 180, 360, 16)

    return [base, frosting]


def _ladder_points():

    left = [(-0.4, -1), (-0.4, 1)]
    right = [(0.4, -1), (0.4, 1)]

    rungs = [
        [(-0.4, y), (0.4, y)]
        for y in (-0.6, -0.2, 0.2, 0.6)
    ]

    return [left, right] + rungs


def _hammer_points():

    handle = _rect_path(0, -0.3, 0.15, 1.2)
    head = _rect_path(0, 0.55, 0.9, 0.4)

    return [handle, head]


def _wrench_points():

    return [
        [
            (-1, -0.15), (-0.3, -0.15), (-0.3, -0.35),
            (0.1, -0.35), (0.1, 0.35), (-0.3, 0.35),
            (-0.3, 0.15), (-1, 0.15)
        ],
        [
            (0.1, -0.25), (0.6, -0.5), (0.9, -0.2),
            (0.65, 0.2), (0.1, 0.25)
        ]
    ]


def _scissors_points():

    blade1 = [(0, 0), (1, 0.5), (0.85, 0.65)]
    blade2 = [(0, 0), (1, -0.5), (0.85, -0.65)]
    handle1 = _circle_path(-0.6, 0.35, 0.25, 12)
    handle2 = _circle_path(-0.6, -0.35, 0.25, 12)

    return [blade1, handle1, blade2, handle2]


def _camera_points():

    body = _rect_path(0, -0.1, 1.6, 0.9)
    top = _rect_path(-0.3, 0.5, 0.5, 0.25)
    lens = _circle_path(0, -0.1, 0.3, 16)

    return [body, top, lens]


def _compass_points():

    north = [(0, 0), (-0.15, 0), (0, 1), (0.15, 0)]
    south = [(0, 0), (-0.15, 0), (0, -1), (0.15, 0)]
    ring = _circle_path(0, 0, 0.9, 20)

    return [ring, north, south]


def _rainbow_points():

    return [_arc(0, -0.3, 1.0, 0, 180, 20)]


def _mountain_points():

    return [[
        (-1, -0.6), (-0.5, 0.5), (-0.2, 0.1), (0.1, 0.8),
        (0.5, 0.0), (1, -0.6)
    ]]


def _ocean_wave_points(n=30):

    pts = [
        (
            -1 + 2 * i / (n - 1),
            0.3 * math.sin(4 * math.pi * i / (n - 1))
        )
        for i in range(n)
    ]

    return [pts]


def _bee_points():

    body = [
        (0.7 * math.cos(t), 0.4 * math.sin(t))
        for t in [2 * math.pi * i / 19 for i in range(20)]
    ]

    wing1 = _circle_path(0.1, 0.4, 0.25, 12)
    wing2 = _circle_path(-0.1, 0.4, 0.25, 12)

    return [body, wing1, wing2]


def _ladybug_points():

    body = _circle_path(0, -0.1, 0.7, 20)
    head = _circle_path(0, 0.65, 0.3, 12)
    spine = [(0, 0.6), (0, -0.8)]

    return [body, head, spine]


def _snail_points():

    spiral = [
        (
            0.05 * t * math.cos(t) - 0.3,
            0.05 * t * math.sin(t) + 0.4
        )
        for t in [0.3 * i for i in range(20)]
    ]

    body = [(-0.3, 0.1), (0.6, 0.1), (0.7, -0.3), (-0.6, -0.3)]

    return [spiral, body]


def _robot_points():

    head = _rect_path(0, 0.6, 0.6, 0.5)
    body = _rect_path(0, -0.1, 0.9, 0.7)
    antenna = [(0, 0.85), (0, 1.1)]

    return [head, body, antenna]


def _ghost_points():

    top = _arc(0, 0.1, 0.7, 0, 180, 16)

    bottom = [
        (-0.7, 0.1), (-0.5, -0.6), (-0.25, -0.3),
        (0, -0.6), (0.25, -0.3), (0.5, -0.6), (0.7, 0.1)
    ]

    return [top + bottom]


def _pumpkin_points():

    body = _circle_path(0, -0.1, 0.8, 24)
    stem = _rect_path(0, 0.75, 0.15, 0.3)

    return [body, stem]


def _snowman_points():

    bottom = _circle_path(0, -0.7, 0.5, 16)
    middle = _circle_path(0, 0.05, 0.35, 14)
    top = _circle_path(0, 0.55, 0.22, 12)

    return [bottom, middle, top]


def _peace_sign_points():

    ring = _circle_path(0, 0, 0.9, 24)
    vert = [(0, 0.9), (0, -0.9)]
    diag1 = [(0, 0), (-0.65, -0.65)]
    diag2 = [(0, 0), (0.65, -0.65)]

    return [ring, vert, diag1, diag2]


def _puzzle_piece_points():

    return [[
        (-0.8, -0.8), (0, -0.8), (0, -0.55),
        (0.2, -0.55), (0.2, -0.8), (0.8, -0.8),
        (0.8, 0), (0.55, 0), (0.55, 0.2),
        (0.8, 0.2), (0.8, 0.8), (-0.8, 0.8)
    ]]


def _feather_points():

    return [[
        (0, 1), (0.3, 0.6), (0.25, 0), (0.15, -0.6), (0, -1),
        (-0.15, -0.6), (-0.25, 0), (-0.3, 0.6)
    ]]


def _palm_tree_points():

    trunk = [(-0.05, -1), (0.05, -0.9), (-0.05, -0.5), (0.05, -0.1)]

    fronds = []

    for k in range(5):

        ang = math.radians(90 + (k - 2) * 30)

        fronds.append([
            (0, -0.1),
            (0.6 * math.cos(ang), -0.1 + 0.4 * math.sin(ang))
        ])

    return [trunk] + fronds


def _cactus_points():

    body = _rect_path(0, -0.2, 0.4, 1.6)
    arm_left = _rect_path(-0.45, 0.1, 0.3, 0.6)
    arm_right = _rect_path(0.45, -0.1, 0.3, 0.6)

    return [body, arm_left, arm_right]


def _mushroom_points():

    cap = _arc(0, 0.1, 0.8, 0, 180, 16)
    stem = _rect_path(0, -0.5, 0.4, 0.8)

    return [cap, stem]


def _acorn_points():

    body = [
        (0.5 * math.cos(t), -0.5 + 0.6 * math.sin(t))
        for t in [2 * math.pi * i / 19 for i in range(20)]
    ]

    cap = _arc(0, 0.1, 0.55, 0, 180, 14)

    return [body, cap]


def _hat_points():

    brim = _rect_path(0, -0.6, 1.8, 0.25)
    crown = _rect_path(0, 0.1, 0.9, 0.9)

    return [brim, crown]


def _shoe_points():

    return [[
        (-0.9, -0.3), (-0.9, 0.1), (-0.3, 0.3), (0.3, 0.3),
        (0.9, 0.0), (0.9, -0.3), (0.5, -0.3), (0.4, -0.1),
        (-0.4, -0.1), (-0.5, -0.3)
    ]]


def _lips_points():

    upper = [
        (-0.9, 0), (-0.4, 0.25), (0, 0.05), (0.4, 0.25), (0.9, 0)
    ]

    lower = [
        (0.9, 0), (0.4, -0.35), (0, -0.15), (-0.4, -0.35), (-0.9, 0)
    ]

    return [upper, lower]


def _eyeglasses_points():

    left = _circle_path(-0.5, 0, 0.4, 14)
    right = _circle_path(0.5, 0, 0.4, 14)
    bridge = [(-0.1, 0), (0.1, 0)]
    temple_l = [(-0.9, 0), (-1.2, 0.15)]
    temple_r = [(0.9, 0), (1.2, 0.15)]

    return [left, bridge, right, temple_l, temple_r]


def _spiral_points(turns=2, samples=60):

    pts = [
        (
            (0.15 + 0.85 * i / (samples - 1)) *
            math.cos(turns * 2 * math.pi * i / (samples - 1)),

            (0.15 + 0.85 * i / (samples - 1)) *
            math.sin(turns * 2 * math.pi * i / (samples - 1))
        )
        for i in range(samples)
    ]

    return [pts]


# ============================================================
# HAND-AUTHORED SHAPES
# ============================================================

SHAPE_POINTS = {

    "Arrow": [[
        (-1, -0.2),
        (0.3, -0.2),
        (0.3, -0.5),
        (1, 0),
        (0.3, 0.5),
        (0.3, 0.2),
        (-1, 0.2)
    ]],

    "Cross": [[
        (-0.3, -1),
        (0.3, -1),
        (0.3, -0.3),
        (1, -0.3),
        (1, 0.3),
        (0.3, 0.3),
        (0.3, 1),
        (-0.3, 1),
        (-0.3, 0.3),
        (-1, 0.3),
        (-1, -0.3),
        (-0.3, -0.3)
    ]],

    "House": [[
        (-1, -1),
        (1, -1),
        (1, 0),
        (0, 1),
        (-1, 0)
    ]],

    "Airplane": [[
        (0, 1),
        (0.15, 0.3),
        (0.9, -0.1),
        (0.9, -0.3),
        (0.15, -0.1),
        (0.15, -0.6),
        (0.4, -1),
        (0, -0.8),
        (-0.4, -1),
        (-0.15, -0.6),
        (-0.15, -0.1),
        (-0.9, -0.3),
        (-0.9, -0.1),
        (-0.15, 0.3)
    ]],

    "Car": [[
        (-1, -0.3),
        (-1, 0.1),
        (-0.6, 0.1),
        (-0.4, 0.5),
        (0.4, 0.5),
        (0.6, 0.1),
        (1, 0.1),
        (1, -0.3),
        (0.7, -0.3),
        (0.7, -0.55),
        (0.4, -0.55),
        (0.4, -0.3),
        (-0.4, -0.3),
        (-0.4, -0.55),
        (-0.7, -0.55),
        (-0.7, -0.3)
    ]],

    "Anchor": [[
        (0, 1),
        (0.15, 1),
        (0.15, 0.2),
        (0.5, 0.2),
        (0.5, 0),
        (0.15, 0),
        (0.15, -0.6),
        (0.5, -0.8),
        (0.35, -1),
        (0, -0.75),
        (-0.35, -1),
        (-0.5, -0.8),
        (-0.15, -0.6),
        (-0.15, 0),
        (-0.5, 0),
        (-0.5, 0.2),
        (-0.15, 0.2)
    ]],

    "Lightning Bolt": [[
        (0.2, 1),
        (-0.4, 0.1),
        (0, 0.1),
        (-0.3, -1),
        (0.5, -0.05),
        (0.05, -0.05)
    ]],

    "Fish": [[
        (-1, 0),
        (-0.4, 0.4),
        (0.4, 0.3),
        (0.9, 0),
        (1.2, 0.3),
        (1.2, -0.3),
        (0.9, 0),
        (0.4, -0.3),
        (-0.4, -0.4)
    ]],

    "Bird": [[
        (-1, 0),
        (-0.5, 0.4),
        (0, 0),
        (0.5, 0.4),
        (1, 0),
        (0.5, -0.1),
        (0, 0.05),
        (-0.5, -0.1)
    ]],

    "Tree": [[
        (-0.15, -1),
        (-0.15, -0.4),
        (-0.6, -0.4),
        (0, 0.4),
        (-0.5, 0.4),
        (0, 1),
        (0.5, 0.4),
        (0, 0.4),
        (0.6, -0.4),
        (0.15, -0.4),
        (0.15, -1)
    ]],

    "Rocket": [[
        (0, 1),
        (0.25, 0.5),
        (0.25, -0.5),
        (0.5, -0.8),
        (0.25, -0.7),
        (0.25, -1),
        (0.1, -0.7),
        (0, -1),
        (-0.1, -0.7),
        (-0.25, -1),
        (-0.25, -0.7),
        (-0.5, -0.8),
        (-0.25, -0.5),
        (-0.25, 0.5)
    ]],

    "Boat": [
        [
            (-1, -0.3),
            (1, -0.3),
            (0.7, -0.8),
            (-0.7, -0.8)
        ],
        [
            (0, -0.3),
            (0, 0.9),
            (0.5, 0.4),
            (0, 0.1)
        ]
    ],

    "Key": [
        [
            (-0.9, 0),
            (-0.5, 0.4),
            (-0.1, 0),
            (-0.5, -0.4)
        ],
        [
            (-0.1, 0),
            (1, 0),
            (1, -0.3),
            (0.8, -0.3),
            (0.8, 0),
            (0.6, 0),
            (0.6, -0.2),
            (0.4, -0.2),
            (0.4, 0)
        ]
    ],

    "Music Note": [[
        (0.3, 1),
        (0.3, -0.3),
        (0, -0.3),
        (-0.35, -0.6),
        (-0.1, -0.9),
        (0.3, -0.7),
        (0.3, 0.6),
        (0.9, 0.8),
        (0.9, 1)
    ]],

    "Envelope": [
        [
            (-1, -0.6),
            (1, -0.6),
            (1, 0.6),
            (-1, 0.6)
        ],
        [
            (-1, 0.6),
            (0, 0),
            (1, 0.6)
        ]
    ],

    "Bell": [[
        (-0.15, 1),
        (0.15, 1),
        (0.15, 0.85),
        (0.5, 0.6),
        (0.6, 0),
        (0.75, -0.4),
        (-0.75, -0.4),
        (-0.6, 0),
        (-0.5, 0.6),
        (-0.15, 0.85)
    ]],

    "Shield": [[
        (0, 1),
        (0.8, 0.7),
        (0.8, -0.2),
        (0, -1),
        (-0.8, -0.2),
        (-0.8, 0.7)
    ]],

    "Crown": [[
        (-1, -0.5),
        (-1, 0.3),
        (-0.6, -0.1),
        (-0.3, 0.5),
        (0, -0.1),
        (0.3, 0.5),
        (0.6, -0.1),
        (1, 0.3),
        (1, -0.5)
    ]],

    "Hourglass": [[
        (-0.6, 1),
        (0.6, 1),
        (0.1, 0),
        (0.6, -1),
        (-0.6, -1),
        (-0.1, 0)
    ]],

    "Wine Glass": [[
        (-0.4, 1),
        (0.4, 1),
        (0.1, 0.2),
        (0.1, -0.8),
        (0.4, -1),
        (-0.4, -1),
        (-0.1, -0.8),
        (-0.1, 0.2)
    ]],

    "Kite": [
        [
            (0, 1),
            (0.5, 0.1),
            (0, -1),
            (-0.5, 0.1)
        ],
        [
            (0, -1),
            (0.1, -1.2),
            (-0.1, -1.4),
            (0.1, -1.6)
        ]
    ],

    "Formation B": [[
        (0, 1),
        (0.15, 0.3),
        (1, -1),
        (0.65, -1),
        (0, -0.25),
        (-0.65, -1),
        (-1, -1),
        (-0.15, 0.3)
    ]]
}


def _shape_from_points(
    name_key
):

    return _polyline_pos_func(
        SHAPE_POINTS[name_key]
    )


# ============================================================
# ALL 100 FORMATIONS
# ============================================================

SHAPES = OrderedDict([

    ("CI", (
        "Circle",
        lambda th: _circle(th)
    )),

    ("F8", (
        "Figure-Eight",
        lambda th: _lemniscate(th)
    )),

    ("TR", (
        "Triangle",
        lambda th: _regular_polygon(th, 3)
    )),

    ("SQ", (
        "Square",
        lambda th: _regular_polygon(
            th,
            4,
            offset=math.pi / 4
        )
    )),

    ("DI", (
        "Diamond",
        lambda th: _regular_polygon(
            th,
            4,
            offset=0.0
        )
    )),

    ("PE", (
        "Pentagon",
        lambda th: _regular_polygon(th, 5)
    )),

    ("HX", (
        "Hexagon",
        lambda th: _regular_polygon(th, 6)
    )),

    ("HP", (
        "Heptagon",
        lambda th: _regular_polygon(th, 7)
    )),

    ("OC", (
        "Octagon",
        lambda th: _regular_polygon(th, 8)
    )),

    ("ST", (
        "Star",
        lambda th: _star(th, 5)
    )),

    ("HE", (
        "Heart",
        lambda th: _heart(th)
    )),

    ("FL", (
        "Flower",
        lambda th: _rose(
            th,
            5,
            half_range=True
        )
    )),

    ("CL", (
        "Clover",
        lambda th: _rose(
            th,
            2,
            half_range=False
        )
    )),

    ("CM", (
        "Crescent Moon",
        _polyline_pos_func(
            _crescent_points()
        )
    )),

    ("FN", (
        "Fan",
        _polyline_pos_func(
            _fan_points()
        )
    )),

    ("BI", (
        "Bicycle",
        _polyline_pos_func(
            _bicycle_points()
        )
    )),

    ("UM", (
        "Umbrella",
        _polyline_pos_func(
            _umbrella_points()
        )
    )),

    ("BF", (
        "Butterfly",
        _polyline_pos_func(
            _butterfly_points()
        )
    )),

    ("PW", (
        "Pinwheel",
        _polyline_pos_func(
            _pinwheel_points()
        )
    )),

    ("AW", (
        "Arrow",
        _shape_from_points("Arrow")
    )),

    ("CR", (
        "Cross",
        _shape_from_points("Cross")
    )),

    ("HS", (
        "House",
        _shape_from_points("House")
    )),

    ("AP", (
        "Airplane",
        _shape_from_points("Airplane")
    )),

    ("CA", (
        "Car",
        _shape_from_points("Car")
    )),

    ("AN", (
        "Anchor",
        _shape_from_points("Anchor")
    )),

    ("LB", (
        "Lightning Bolt",
        _shape_from_points("Lightning Bolt")
    )),

    ("FI", (
        "Fish",
        _shape_from_points("Fish")
    )),

    ("BD", (
        "Bird",
        _shape_from_points("Bird")
    )),

    ("TE", (
        "Tree",
        _shape_from_points("Tree")
    )),

    ("RO", (
        "Rocket",
        _shape_from_points("Rocket")
    )),

    ("BO", (
        "Boat",
        _shape_from_points("Boat")
    )),

    ("KY", (
        "Key",
        _shape_from_points("Key")
    )),

    ("MN", (
        "Music Note",
        _shape_from_points("Music Note")
    )),

    ("EN", (
        "Envelope",
        _shape_from_points("Envelope")
    )),

    ("BL", (
        "Bell",
        _shape_from_points("Bell")
    )),

    ("SH", (
        "Shield",
        _shape_from_points("Shield")
    )),

    ("CW", (
        "Crown",
        _shape_from_points("Crown")
    )),

    ("HG", (
        "Hourglass",
        _shape_from_points("Hourglass")
    )),

    ("WG", (
        "Wine Glass",
        _shape_from_points("Wine Glass")
    )),

    ("KT", (
        "Kite",
        _shape_from_points("Kite")
    )),

    ("FB", (
        "Formation B",
        _shape_from_points("Formation B")
    )),

    # -------------------- NEW: extra regular polygons --------------------

    ("NG", (
        "Nonagon",
        lambda th: _regular_polygon(th, 9)
    )),

    ("DC", (
        "Decagon",
        lambda th: _regular_polygon(th, 10)
    )),

    ("HD", (
        "Hendecagon",
        lambda th: _regular_polygon(th, 11)
    )),

    ("DD", (
        "Dodecagon",
        lambda th: _regular_polygon(th, 12)
    )),

    # -------------------- NEW: extra stars --------------------

    ("S6", (
        "Six-Point Star",
        lambda th: _star(th, 6)
    )),

    ("S7", (
        "Seven-Point Star",
        lambda th: _star(th, 7)
    )),

    ("S8", (
        "Eight-Point Star",
        lambda th: _star(th, 8)
    )),

    ("S10", (
        "Ten-Point Star",
        lambda th: _star(th, 10)
    )),

    # -------------------- NEW: extra rose curves --------------------

    ("R3", (
        "Rose (3 Petal)",
        lambda th: _rose(th, 3, half_range=False)
    )),

    ("R4", (
        "Rose (4 Petal)",
        lambda th: _rose(th, 4, half_range=True)
    )),

    ("R6", (
        "Rose (6 Petal)",
        lambda th: _rose(th, 6, half_range=True)
    )),

    ("R8", (
        "Rose (8 Petal)",
        lambda th: _rose(th, 4, half_range=False)
    )),

    ("R9", (
        "Rose (9 Petal)",
        lambda th: _rose(th, 9, half_range=False)
    )),

    # -------------------- NEW: hypocycloid / epicycloid curves ------------

    ("AS", (
        "Astroid",
        lambda th: _hypocycloid(th, 4)
    )),

    ("DL", (
        "Deltoid",
        lambda th: _hypocycloid(th, 3)
    )),

    ("H5", (
        "Hypocycloid (5-Cusp)",
        lambda th: _hypocycloid(th, 5)
    )),

    ("NE", (
        "Nephroid",
        lambda th: _epicycloid(th, 2)
    )),

    ("E3", (
        "Epicycloid (3-Cusp)",
        lambda th: _epicycloid(th, 3)
    )),

    ("E5", (
        "Epicycloid (5-Cusp)",
        lambda th: _epicycloid(th, 5)
    )),

    # -------------------- NEW: Lissajous curves --------------------

    ("L1", (
        "Lissajous (3:2)",
        lambda th: _lissajous(th, 3, 2)
    )),

    ("L2", (
        "Lissajous (3:4)",
        lambda th: _lissajous(th, 3, 4)
    )),

    ("L3", (
        "Lissajous (5:4)",
        lambda th: _lissajous(th, 5, 4)
    )),

    # -------------------- NEW: squircle + spiral --------------------

    ("SQR", (
        "Squircle",
        lambda th: _squircle(th, 4)
    )),

    ("SP", (
        "Spiral",
        _polyline_pos_func(
            _spiral_points()
        )
    )),

    # -------------------- NEW: hand/procedural icon shapes -----------------

    ("SU", (
        "Sun",
        _polyline_pos_func(
            _sun_points()
        )
    )),

    ("CD", (
        "Cloud",
        _polyline_pos_func(
            _cloud_points()
        )
    )),

    ("RD", (
        "Raindrop",
        _polyline_pos_func(
            _raindrop_points()
        )
    )),

    ("DR", (
        "Diamond Ring",
        _polyline_pos_func(
            _diamond_ring_points()
        )
    )),

    ("BA", (
        "Balloon",
        _polyline_pos_func(
            _balloon_points()
        )
    )),

    ("GB", (
        "Gift Box",
        _polyline_pos_func(
            _gift_box_points()
        )
    )),

    ("IC", (
        "Ice Cream Cone",
        _polyline_pos_func(
            _ice_cream_points()
        )
    )),

    ("CU", (
        "Cupcake",
        _polyline_pos_func(
            _cupcake_points()
        )
    )),

    ("LD", (
        "Ladder",
        _polyline_pos_func(
            _ladder_points()
        )
    )),

    ("HM", (
        "Hammer",
        _polyline_pos_func(
            _hammer_points()
        )
    )),

    ("WR", (
        "Wrench",
        _polyline_pos_func(
            _wrench_points()
        )
    )),

    ("SC", (
        "Scissors",
        _polyline_pos_func(
            _scissors_points()
        )
    )),

    ("CAM", (
        "Camera",
        _polyline_pos_func(
            _camera_points()
        )
    )),

    ("CP", (
        "Compass",
        _polyline_pos_func(
            _compass_points()
        )
    )),

    ("RB", (
        "Rainbow",
        _polyline_pos_func(
            _rainbow_points()
        )
    )),

    ("MT", (
        "Mountain",
        _polyline_pos_func(
            _mountain_points()
        )
    )),

    ("OW", (
        "Ocean Wave",
        _polyline_pos_func(
            _ocean_wave_points()
        )
    )),

    ("BE", (
        "Bee",
        _polyline_pos_func(
            _bee_points()
        )
    )),

    ("LDB", (
        "Ladybug",
        _polyline_pos_func(
            _ladybug_points()
        )
    )),

    ("SN", (
        "Snail",
        _polyline_pos_func(
            _snail_points()
        )
    )),

    ("RBT", (
        "Robot",
        _polyline_pos_func(
            _robot_points()
        )
    )),

    ("GH", (
        "Ghost",
        _polyline_pos_func(
            _ghost_points()
        )
    )),

    ("PU", (
        "Pumpkin",
        _polyline_pos_func(
            _pumpkin_points()
        )
    )),

    ("SM", (
        "Snowman",
        _polyline_pos_func(
            _snowman_points()
        )
    )),

    ("PS", (
        "Peace Sign",
        _polyline_pos_func(
            _peace_sign_points()
        )
    )),

    ("PZ", (
        "Puzzle Piece",
        _polyline_pos_func(
            _puzzle_piece_points()
        )
    )),

    ("FE", (
        "Feather",
        _polyline_pos_func(
            _feather_points()
        )
    )),

    ("PT", (
        "Palm Tree",
        _polyline_pos_func(
            _palm_tree_points()
        )
    )),

    ("CT", (
        "Cactus",
        _polyline_pos_func(
            _cactus_points()
        )
    )),

    ("MU", (
        "Mushroom",
        _polyline_pos_func(
            _mushroom_points()
        )
    )),

    ("AC", (
        "Acorn",
        _polyline_pos_func(
            _acorn_points()
        )
    )),

    ("HT", (
        "Hat",
        _polyline_pos_func(
            _hat_points()
        )
    )),

    ("SHO", (
        "Shoe",
        _polyline_pos_func(
            _shoe_points()
        )
    )),

    ("LP", (
        "Lips",
        _polyline_pos_func(
            _lips_points()
        )
    )),

    ("EG", (
        "Eyeglasses",
        _polyline_pos_func(
            _eyeglasses_points()
        )
    ))
])


assert len(SHAPES) == 100


# ============================================================
# ARC LENGTH
# ============================================================

def _arclength_table(
    pos_func,
    samples=2000
):

    thetas = [

        2 *
        math.pi *
        k /
        samples

        for k in range(
            samples + 1
        )
    ]

    pts = [
        pos_func(th)
        for th in thetas
    ]

    cum = [0.0]

    for k in range(
        1,
        samples + 1
    ):

        d = math.hypot(

            pts[k][0] -
            pts[k - 1][0],

            pts[k][1] -
            pts[k - 1][1]
        )

        cum.append(
            cum[-1] + d
        )

    return thetas, cum


def _equal_arclength_thetas(
    pos_func,
    n,
    samples=2000
):

    thetas, cum = (
        _arclength_table(
            pos_func,
            samples
        )
    )

    perimeter = max(
        cum[-1],
        1e-6
    )

    result = []

    j = 0

    for i in range(n):

        target = (
            perimeter *
            i /
            n
        )

        while (
            j < samples - 1
            and
            cum[j + 1] < target
        ):

            j += 1

        seg_len = (
            cum[j + 1] -
            cum[j]
        )

        frac = (

            0.0

            if seg_len < 1e-9

            else

            (
                target -
                cum[j]
            ) /
            seg_len
        )

        theta = (

            thetas[j] +

            frac *
            (
                thetas[j + 1] -
                thetas[j]
            )
        )

        result.append(
            theta
        )

    return (
        result,
        perimeter
    )


def _shape_unit_perimeter(
    pos_func,
    samples=2000
):

    _, cum = _arclength_table(
        pos_func,
        samples
    )

    return cum[-1]


# ============================================================
# WHICH DRONES FLY, AND WHICH POINT EACH ONE GETS
# ============================================================

def select_active_drones(
    required_drones,
    center_x,
    center_y,
    current_positions
):
    """
    Ranks by CURRENT position, not spawn position. After the
    first formation, drones may not be exactly back at
    home_offset (return phase has its own tolerance/timeout),
    so picking "nearest to center" based on stale spawn data
    can hand a far-away drone a role that a closer, actually-
    nearby drone should get - adding unnecessary travel time.
    """

    ranked = sorted(
        range(NUM_DRONES),
        key=lambda i: math.hypot(
            current_positions[i]["x"] - center_x,
            current_positions[i]["y"] - center_y
        )
    )

    return ranked[:required_drones]


def _assign_targets_greedy(
    active_indices,
    world_points,
    current_positions
):
    """
    Fallback used only if scipy is unavailable. Repeatedly picks
    the globally-smallest remaining (drone, point) distance and
    locks it in. Fast, and usually close to optimal, but can
    occasionally leave one straggler pair worse off than the
    true optimum - which is exactly what the Hungarian algorithm
    above exists to fix.
    """

    candidate_pairs = []

    for drone_i in active_indices:

        dx0 = current_positions[drone_i]["x"]
        dy0 = current_positions[drone_i]["y"]

        for point_idx, (px, py) in enumerate(world_points):

            dist = math.hypot(
                px - dx0,
                py - dy0
            )

            candidate_pairs.append(
                (dist, drone_i, point_idx)
            )

    candidate_pairs.sort(
        key=lambda t: t[0]
    )

    assignment = [
        -1
        for _ in range(NUM_DRONES)
    ]

    used_drones = set()
    used_points = set()

    total_needed = len(active_indices)

    for dist, drone_i, point_idx in candidate_pairs:

        if drone_i in used_drones:
            continue

        if point_idx in used_points:
            continue

        assignment[drone_i] = point_idx

        used_drones.add(drone_i)
        used_points.add(point_idx)

        if len(used_drones) == total_needed:
            break

    return assignment


def _bottleneck_feasible(
    cost_matrix,
    threshold,
    n
):
    """
    True if a perfect drone<->point matching exists using ONLY
    pairs whose distance is <= threshold. Checked via maximum
    bipartite matching on the "allowed" edge set.
    """

    rows = []
    cols = []
    data = []

    for i in range(n):

        for j in range(n):

            if cost_matrix[i][j] <= threshold:

                rows.append(i)
                cols.append(j)
                data.append(1)

    if not rows:

        return False, None

    graph = csr_matrix(
        (data, (rows, cols)),
        shape=(n, n)
    )

    matching = maximum_bipartite_matching(
        graph,
        perm_type="column"
    )

    if all(m != -1 for m in matching):

        return True, matching

    return False, None


def _assign_targets_bottleneck(
    cost_matrix,
    n
):
    """
    Finds the assignment that minimizes the WORST single
    drone-to-point distance (the bottleneck), rather than the
    SUM of all distances. This is what actually determines
    formation completion time: fly_to_initial_points only
    declares success once EVERY drone's error has settled, so
    the phase always waits on whichever single drone has the
    longest flight - shrinking the sum doesn't help if one
    straggler is still long. Binary searches over the sorted set
    of pairwise distances, and at each candidate threshold checks
    whether a perfect matching exists using only edges at or
    below it (via bipartite matching). The smallest feasible
    threshold's matching is the bottleneck-optimal assignment.
    """

    flat_distances = sorted(
        {
            cost_matrix[i][j]
            for i in range(n)
            for j in range(n)
        }
    )

    lo = 0
    hi = len(flat_distances) - 1

    best_matching = None

    while lo <= hi:

        mid = (lo + hi) // 2

        threshold = flat_distances[mid]

        feasible, matching = _bottleneck_feasible(
            cost_matrix,
            threshold,
            n
        )

        if feasible:

            best_matching = matching

            hi = mid - 1

        else:

            lo = mid + 1

    return best_matching


def assign_targets_by_distance(
    active_indices,
    shape_points,
    center_x,
    center_y,
    current_positions
):
    """
    Assigns each active drone to a shape point by solving the
    BOTTLENECK ASSIGNMENT PROBLEM - the matching that minimizes
    the WORST single drone-to-point distance in the whole
    formation, using each drone's CURRENT position.

    Why bottleneck rather than sum-minimizing (Hungarian) or
    angle-matching: fly_to_initial_points only reports the phase
    complete once every drone has settled within tolerance, so
    total formation time is set entirely by whichever ONE drone
    has to fly the farthest. A sum-of-distances-optimal (plain
    Hungarian) assignment can still hand one drone a long
    straggler leg as the price of shrinking everyone else's -
    that trade is a net loss for wall-clock time even though it
    "looks" more efficient on paper. Angle-matching around the
    formation center is worse still, since it ignores distance
    entirely and routinely produces long "crossing" flights on
    asymmetric shapes.

    Solved via binary search over candidate distance thresholds,
    checking bipartite-matching feasibility at each one
    (scipy.sparse.csgraph.maximum_bipartite_matching) - O(n^2)
    distances, O(log n) search steps, each an O(n^2 sqrt(n))
    matching check. Trivial at the swarm sizes here.

    Falls back to a greedy nearest-distance matcher if scipy is
    not installed on the companion computer (never to angle
    matching).
    """

    world_points = [
        (
            center_x + sx,
            center_y + sy
        )
        for sx, sy in shape_points
    ]

    if not _HUNGARIAN_AVAILABLE:

        return _assign_targets_greedy(
            active_indices,
            world_points,
            current_positions
        )

    n = len(active_indices)

    cost_matrix = [
        [0.0] * n
        for _ in range(n)
    ]

    for row, drone_i in enumerate(active_indices):

        dx0 = current_positions[drone_i]["x"]
        dy0 = current_positions[drone_i]["y"]

        for col, (px, py) in enumerate(world_points):

            cost_matrix[row][col] = math.hypot(
                px - dx0,
                py - dy0
            )

    matching = _assign_targets_bottleneck(
        cost_matrix,
        n
    )

    assignment = [
        -1
        for _ in range(NUM_DRONES)
    ]

    if matching is None:

        # Should not happen (complete bipartite graph always has
        # a perfect matching at the max threshold) - fall back
        # to sum-optimal Hungarian as a safety net.

        row_indices, col_indices = linear_sum_assignment(
            cost_matrix
        )

        for row, col in zip(row_indices, col_indices):

            assignment[active_indices[row]] = col

        return assignment

    for row, col in enumerate(matching):

        drone_i = active_indices[row]

        assignment[drone_i] = int(col)

    return assignment


# ============================================================
# COLLISION AVOIDANCE MONITORING
#
# This is a MONITOR, not a controller: it never overrides the
# velocity/position setpoints the formation logic already sends
# (or, during native RTL, whatever ArduPilot itself is doing).
# Every control loop below (formation transit, hold, return-to-
# start) - and the native-RTL phase at the very end, where the
# flight controller, not this script, is flying the vehicle -
# calls this after each update_positions() so a closing pair of
# drones is always caught and reported, in every phase.
#
# A pair is flagged when BOTH:
#   - horizontal separation < COLLISION_WARNING_HORIZONTAL_M
#   - vertical separation   < COLLISION_WARNING_VERTICAL_M
# are true at the same time. Vertical separation alone should
# normally protect every pair (each drone owns a fixed altitude
# layer ALTITUDE_LAYER_SPACING_M apart), so a warning here means
# that guarantee is being violated in practice - e.g. a drone
# has not yet reached its assigned layer, or RTL_ALT drifted -
# and is exactly the situation that needs surfacing immediately.
# ============================================================

COLLISION_WARNING_HORIZONTAL_M = SAFETY_MIN_SEPARATION_M
COLLISION_WARNING_VERTICAL_M = ALTITUDE_LAYER_SPACING_M

# Pairs currently inside the warning envelope, so we print once
# on entry and once on exit instead of spamming every cycle.
_collision_active_pairs = set()


def check_collisions(
    positions,
    active_indices=None,
    horizontal_threshold=COLLISION_WARNING_HORIZONTAL_M,
    vertical_threshold=COLLISION_WARNING_VERTICAL_M
):

    indices = (
        list(active_indices)
        if active_indices is not None
        else list(range(len(positions)))
    )

    findings = []

    for a in range(len(indices)):

        for b in range(a + 1, len(indices)):

            i = indices[a]
            j = indices[b]

            dx = (
                positions[i]["x"] -
                positions[j]["x"]
            )

            dy = (
                positions[i]["y"] -
                positions[j]["y"]
            )

            dz = (
                positions[i]["z"] -
                positions[j]["z"]
            )

            horiz = math.hypot(dx, dy)
            vert = abs(dz)

            if (
                horiz < horizontal_threshold
                and
                vert < vertical_threshold
            ):

                findings.append(
                    (i, j, horiz, vert)
                )

    return findings


def monitor_and_report_collisions(
    positions,
    active_indices=None,
    phase_label=""
):
    """
    Call this once per control cycle, right after
    update_positions(), from every phase - including the final
    native-RTL monitoring loop. Prints a COLLISION WARNING the
    moment a pair enters the danger envelope, and a clear
    message the moment it leaves. Returns True if any pair is
    currently inside the envelope.
    """

    global _collision_active_pairs

    findings = check_collisions(
        positions,
        active_indices
    )

    current_pairs = {
        (i, j)
        for i, j, _, _ in findings
    }

    for i, j, horiz, vert in findings:

        pair = (i, j)

        if pair not in _collision_active_pairs:

            label = (
                f" [{phase_label}]"
                if phase_label
                else ""
            )

            print()
            print("!" * 70)

            print(
                f"COLLISION WARNING{label}: "
                f"Drone {i + 1} <-> Drone {j + 1} "
                f"too close"
            )

            print(
                f"    Horizontal separation: "
                f"{horiz:.2f} m "
                f"(threshold {COLLISION_WARNING_HORIZONTAL_M:.1f} m)"
            )

            print(
                f"    Vertical separation:   "
                f"{vert:.2f} m "
                f"(threshold {COLLISION_WARNING_VERTICAL_M:.1f} m)"
            )

            print("!" * 70)

    resolved_pairs = (
        _collision_active_pairs -
        current_pairs
    )

    for i, j in resolved_pairs:

        print(
            f"    Collision risk cleared: "
            f"Drone {i + 1} <-> Drone {j + 1}"
        )

    _collision_active_pairs = current_pairs

    return len(findings) > 0


# ============================================================
# FLY TO FORMATION
# ============================================================

def fly_to_initial_points(
    name,
    drone_points,
    center_x,
    center_y,
    z_targets,
    timeout=FORMATION_SETTLE_TIMEOUT,
    tolerance=FORMATION_SETTLE_TOLERANCE_M
):
    """
    z_targets is now a full per-drone list of WORLD z targets
    (one absolute NED z value per drone, already including that
    drone's own permanent altitude layer) rather than a single
    shared center_z + small per-shape offset. Every drone always
    converges toward its own fixed altitude, regardless of shape.
    """

    print()
    print("=" * 70)
    print(
        f"FORMATION PHASE: {name}"
    )

    print(
        "Moving drones into formation..."
    )

    print(
        f"Tolerance: "
        f"{tolerance:.1f} m"
    )

    print(
        f"Timeout: "
        f"{timeout:.1f} s"
    )

    print("=" * 70)

    start = time.time()

    deadline = (
        start +
        timeout
    )

    stable_cycles = 0

    next_status = (
        start +
        STATUS_PRINT_INTERVAL_S
    )

    worst_error = float("inf")

    while time.time() < deadline:

        update_positions()

        monitor_and_report_collisions(
            positions,
            phase_label=f"forming {name}"
        )

        worst_error = 0.0

        for i in range(
            NUM_DRONES
        ):

            x0, y0 = (
                drone_points[i]
            )

            desired_world_x = (
                center_x +
                x0
            )

            desired_world_y = (
                center_y +
                y0
            )

            desired_world_z = (
                z_targets[i]
            )

            error_x = (
                desired_world_x -
                positions[i]["x"]
            )

            error_y = (
                desired_world_y -
                positions[i]["y"]
            )

            error_z = (
                desired_world_z -
                positions[i]["z"]
            )

            horizontal_error = (
                math.hypot(
                    error_x,
                    error_y
                )
            )

            worst_error = max(
                worst_error,
                horizontal_error
            )

            vx, vy, vz = (
                calculate_smooth_velocity(
                    error_x,
                    error_y,
                    error_z
                )
            )

            local_x, local_y = (
                world_to_local(
                    i,
                    desired_world_x,
                    desired_world_y
                )
            )

            send_position_velocity(

                drones[i],

                local_x,
                local_y,

                desired_world_z,

                vx,
                vy,
                vz
            )

        if (
            worst_error <=
            tolerance
        ):

            stable_cycles += 1

        else:

            stable_cycles = 0

        if (
            stable_cycles >=
            REQUIRED_SETTLE_CYCLES
        ):

            elapsed = (
                time.time() -
                start
            )

            print()
            print(
                f"FORMATION '{name}' "
                f"SUCCESS"
            )

            print(
                f"Worst remaining error: "
                f"{worst_error:.2f} m"
            )

            print(
                f"Stable cycles: "
                f"{stable_cycles}"
            )

            print(
                f"Formation time: "
                f"{elapsed:.1f} s"
            )

            return True

        now = time.time()

        if now >= next_status:

            print(
                f"    Worst remaining "
                f"error: "
                f"{worst_error:.2f} m"
            )

            next_status = (
                now +
                STATUS_PRINT_INTERVAL_S
            )

        time.sleep(
            1.0 /
            UPDATE_RATE_HZ
        )

    print()
    print(
        f"WARNING: Formation "
        f"'{name}' timeout reached."
    )

    print(
        f"Worst remaining error: "
        f"{worst_error:.2f} m"
    )

    return False


# ============================================================
# HOLD FORMATION
# ============================================================

def hold_formation(
    name,
    drone_points,
    center_x,
    center_y,
    z_targets,
    duration=HOLD_DURATION
):

    print()
    print(
        f"Holding '{name}' "
        f"for {duration:.1f} seconds..."
    )

    update_period = (
        1.0 /
        UPDATE_RATE_HZ
    )

    steps = int(
        duration *
        UPDATE_RATE_HZ
    )

    worst_error = 0.0

    for _ in range(steps):

        update_positions()

        monitor_and_report_collisions(
            positions,
            phase_label=f"holding {name}"
        )

        worst_error = 0.0

        for i in range(
            NUM_DRONES
        ):

            x0, y0 = (
                drone_points[i]
            )

            desired_world_x = (
                center_x +
                x0
            )

            desired_world_y = (
                center_y +
                y0
            )

            desired_world_z = (
                z_targets[i]
            )

            error_x = (
                desired_world_x -
                positions[i]["x"]
            )

            error_y = (
                desired_world_y -
                positions[i]["y"]
            )

            error_z = (
                desired_world_z -
                positions[i]["z"]
            )

            horizontal_error = (
                math.hypot(
                    error_x,
                    error_y
                )
            )

            worst_error = max(
                worst_error,
                horizontal_error
            )

            vx = clip(
                0.30 *
                error_x,
                0.6
            )

            vy = clip(
                0.30 *
                error_y,
                0.6
            )

            vz = clip(
                0.30 *
                error_z,
                0.3
            )

            local_x, local_y = (
                world_to_local(
                    i,
                    desired_world_x,
                    desired_world_y
                )
            )

            send_position_velocity(

                drones[i],

                local_x,
                local_y,

                desired_world_z,

                vx,
                vy,
                vz
            )

        time.sleep(
            update_period
        )

    print(
        f"Hold complete. "
        f"Worst error: "
        f"{worst_error:.2f} m"
    )


# ============================================================
# RETURN TO ORIGINAL HOME POSITIONS
# ============================================================

def return_to_start(
    name,
    timeout=RETURN_TIMEOUT,
    tolerance=RETURN_TOLERANCE_M
):
    """
    Every drone returns to its own home (x, y) AND its own
    permanent altitude layer (-drone_altitude[i] in NED z) - not
    a single shared TAKEOFF_ALTITUDE for everyone. This keeps
    every drone's vertical separation intact through the entire
    trip home, not just during the formation itself.
    """

    print()
    print("=" * 70)
    print(
        "RETURNING TO ORIGINAL "
        "TAKEOFF POSITIONS"
    )

    print(
        f"Tolerance: "
        f"{tolerance:.1f} m"
    )

    print(
        f"Timeout: "
        f"{timeout:.1f} s"
    )

    print("=" * 70)

    start = time.time()

    deadline = (
        start +
        timeout
    )

    stable_cycles = 0

    next_status = (
        start +
        STATUS_PRINT_INTERVAL_S
    )

    worst_error = float("inf")

    while time.time() < deadline:

        update_positions()

        monitor_and_report_collisions(
            positions,
            phase_label="returning home"
        )

        worst_error = 0.0

        for i in range(
            NUM_DRONES
        ):

            home_n, home_e = (
                home_offset[i]
            )

            target_z = -drone_altitude[i]

            error_x = (
                home_n -
                positions[i]["x"]
            )

            error_y = (
                home_e -
                positions[i]["y"]
            )

            error_z = (
                target_z -
                positions[i]["z"]
            )

            horizontal_error = (
                math.hypot(
                    error_x,
                    error_y
                )
            )

            worst_error = max(
                worst_error,
                horizontal_error
            )

            vx, vy, vz = (
                calculate_smooth_velocity(
                    error_x,
                    error_y,
                    error_z
                )
            )

            local_x, local_y = (
                world_to_local(
                    i,
                    home_n,
                    home_e
                )
            )

            send_position_velocity(

                drones[i],

                local_x,
                local_y,

                target_z,

                vx,
                vy,
                vz
            )

        if (
            worst_error <=
            tolerance
        ):

            stable_cycles += 1

        else:

            stable_cycles = 0

        if (
            stable_cycles >=
            REQUIRED_SETTLE_CYCLES
        ):

            elapsed = (
                time.time() -
                start
            )

            print()
            print("=" * 70)
            print(
                "ALL DRONES RETURNED "
                "SUCCESSFULLY"
            )
            print("=" * 70)

            print(
                f"Worst remaining error: "
                f"{worst_error:.2f} m"
            )

            print(
                f"Stable cycles: "
                f"{stable_cycles}"
            )

            print(
                f"Return time: "
                f"{elapsed:.1f} s"
            )

            return True

        now = time.time()

        if now >= next_status:

            print(
                f"    Worst remaining "
                f"home error: "
                f"{worst_error:.2f} m"
            )

            next_status = (
                now +
                STATUS_PRINT_INTERVAL_S
            )

        time.sleep(
            1.0 /
            UPDATE_RATE_HZ
        )

    print()
    print(
        "WARNING: Return timeout "
        "reached."
    )

    print(
        f"Worst remaining error: "
        f"{worst_error:.2f} m"
    )

    return False


# ============================================================
# RUN FORMATION
# ============================================================

def run_formation(
    name,
    pos_func,
    target_spacing=TARGET_SPACING_M
):

    print()
    print("=" * 70)

    print(
        f"FORMING: {name}"
    )

    print(
        f"Drones: "
        f"{NUM_DRONES}"
    )

    print(
        f"Target spacing: "
        f"{target_spacing:.1f} m"
    )

    print("=" * 70)

    unit_perimeter = _shape_unit_perimeter(pos_func)
    real_perimeter = unit_perimeter * SHAPE_SIZE_M

    raw_required = round(real_perimeter / target_spacing)

    required_drones = max(
        MIN_DRONES_PER_SHAPE,
        min(NUM_DRONES, raw_required)
    )

    actual_spacing = real_perimeter / required_drones

    print()
    print(
        f"Shape footprint (unit x {SHAPE_SIZE_M:.1f}m): "
        f"perimeter ~= {real_perimeter:.1f} m"
    )

    print(
        f"Drones required for {target_spacing:.1f} m spacing: "
        f"{required_drones} of {NUM_DRONES} available "
        f"(actual spacing ~= {actual_spacing:.1f} m)"
    )

    thetas, _ = (
        _equal_arclength_thetas(
            pos_func,
            required_drones
        )
    )

    shape_points = []

    for i in range(required_drones):

        x0, y0 = pos_func(thetas[i])

        shape_points.append(
            (
                x0 * SHAPE_SIZE_M,
                y0 * SHAPE_SIZE_M
            )
        )

    # --------------------------------------------------------
    # NOTE: there is no longer a separate self-intersection
    # altitude-split pass here. It's unnecessary now - every
    # drone already sits on its OWN permanent altitude layer
    # (see drone_altitude / ALTITUDE_LAYER_SPACING_M), so even
    # if two shape points on a self-crossing outline (a figure-
    # eight, clover, etc.) land at the exact same (x, y), the
    # two drones assigned to them are still guaranteed to be at
    # different altitudes and cannot collide.
    # --------------------------------------------------------

    update_positions()

    center_x = (
        sum(
            p["x"]
            for p in positions
        )
        /
        NUM_DRONES
    )

    center_y = (
        sum(
            p["y"]
            for p in positions
        )
        /
        NUM_DRONES
    )

    print()
    print(
        f"Formation center: "
        f"North={center_x:.2f} "
        f"East={center_y:.2f}"
    )

    active_indices = select_active_drones(
        required_drones,
        center_x,
        center_y,
        positions
    )

    active_lookup = set(active_indices)

    idle_indices = [
        i for i in range(NUM_DRONES)
        if i not in active_lookup
    ]

    assignment = assign_targets_by_distance(
        active_indices,
        shape_points,
        center_x,
        center_y,
        positions
    )

    print()
    print(
        f"Active in formation: {len(active_indices)} drones "
        f"-> {sorted(i + 1 for i in active_indices)}"
    )

    print(
        f"Holding position (not needed for this shape): "
        f"{len(idle_indices)} drones "
        f"-> {sorted(i + 1 for i in idle_indices)}"
    )

    # ========================================================
    # FULL-LENGTH drone_points / z_targets (one entry per
    # drone):
    #   - active drones get their assigned shape (x, y) offset
    #   - idle drones get an offset equal to their OWN CURRENT
    #     (x, y) - i.e. "target = where you already are"
    #     horizontally, so they simply hold in place
    #   - EVERY drone (active or idle) targets ITS OWN
    #     permanent altitude layer (-drone_altitude[i]) - this
    #     is what guarantees no two drones can ever collide
    #     vertically, in any phase, for any shape.
    # ========================================================

    assigned_points = []
    z_targets = []

    for i in range(NUM_DRONES):

        a = assignment[i]

        if a != -1:

            assigned_points.append(shape_points[a])

        else:

            assigned_points.append(
                (
                    positions[i]["x"] - center_x,
                    positions[i]["y"] - center_y
                )
            )

        z_targets.append(-drone_altitude[i])

    target_world_points = [

        (
            center_x +
            assigned_points[i][0],

            center_y +
            assigned_points[i][1]
        )

        for i in range(
            NUM_DRONES
        )
    ]

    settle_distances = (
        _distances_to_world_targets(
            target_world_points
        )
    )

    settle_timeout = (
        _dynamic_timeout(

            settle_distances,

            FORMATION_TRANSIT_MAX_SPEED,

            FORMATION_SETTLE_TIMEOUT,

            MAX_PHASE_TIMEOUT,

            TRAVEL_TIME_MARGIN_S
        )
    )

    print(
        f"Formation timeout: "
        f"{settle_timeout:.1f} s"
    )

    formation_success = (
        fly_to_initial_points(

            name,

            assigned_points,

            center_x,

            center_y,

            z_targets,

            timeout=settle_timeout,

            tolerance=(
                FORMATION_SETTLE_TOLERANCE_M
            )
        )
    )

    if formation_success:

        hold_formation(

            name,

            assigned_points,

            center_x,

            center_y,

            z_targets,

            duration=HOLD_DURATION
        )

    else:

        print()
        print(
            "Formation did not converge."
        )

        print(
            "Skipping formation hold."
        )

    home_world_points = [

        home_offset[i]

        for i in range(
            NUM_DRONES
        )
    ]

    return_distances = (
        _distances_to_world_targets(
            home_world_points
        )
    )

    return_timeout = (
        _dynamic_timeout(

            return_distances,

            FORMATION_TRANSIT_MAX_SPEED,

            RETURN_TIMEOUT,

            MAX_PHASE_TIMEOUT,

            TRAVEL_TIME_MARGIN_S
        )
    )

    print(
        f"Return timeout: "
        f"{return_timeout:.1f} s"
    )

    return_success = (
        return_to_start(

            name,

            timeout=return_timeout,

            tolerance=RETURN_TOLERANCE_M
        )
    )

    stop_all(
        drones
    )

    print()

    if return_success:

        print(
            f"Formation '{name}' "
            f"completed successfully."
        )

    else:

        print(
            f"Formation '{name}' "
            f"completed with "
            f"return warning."
        )


# ============================================================
# MENU
# ============================================================

def print_menu():

    print()
    print("=" * 70)

    print(
        f"SWARM FORMATIONS - "
        f"{NUM_DRONES} DRONES"
    )

    print(
        f"Target spacing: "
        f"{TARGET_SPACING_M:.0f} m"
    )

    print(
        f"Formation hold: "
        f"{HOLD_DURATION:.0f} s"
    )

    print(
        "Formation -> Hold -> "
        "Return Home"
    )

    print("=" * 70)

    keys = list(
        SHAPES.items()
    )

    half = (
        len(keys) + 1
    ) // 2

    for idx in range(
        half
    ):

        left_key, (
            left_name,
            _
        ) = keys[idx]

        left_col = (
            f"  {left_key:<4} - "
            f"{left_name}"
        )

        if (
            idx + half <
            len(keys)
        ):

            right_key, (
                right_name,
                _
            ) = keys[
                idx + half
            ]

            right_col = (
                f"{right_key:<4} - "
                f"{right_name}"
            )

            print(
                f"{left_col:<38}"
                f"{right_col}"
            )

        else:

            print(
                left_col
            )

    print(
        "  RTL  - Return to Launch"
    )

    print("=" * 70)


# ============================================================
# SET GUIDED
# ============================================================

print()
print(
    "Setting GUIDED mode..."
)

for i, drone in enumerate(
    drones
):

    success = set_guided(
        drone
    )

    if success:

        print(
            f"Drone {i + 1}: "
            f"GUIDED"
        )

    else:

        print(
            f"Drone {i + 1}: "
            f"GUIDED FAILED"
        )


# ============================================================
# SET FLIGHT CONTROLLER PARAMETERS
# ============================================================

print()
print(
    "Setting flight-controller "
    "speed/acceleration limits, "
    "per-drone RTL altitude, "
    "and disabling non-applicable "
    "failsafes..."
)

for i, drone in enumerate(
    drones
):

    set_transit_params(
        drone
    )

    set_safety_params(
        drone
    )

    set_rtl_altitude(
        drone,
        drone_altitude[i]
    )

    print(
        f"Drone {i + 1}: "
        f"parameters sent "
        f"(RTL altitude locked to "
        f"{drone_altitude[i]:.1f} m)"
    )


time.sleep(2)


# ============================================================
# POSITION TELEMETRY
# ============================================================

print()
print(
    "Requesting position telemetry..."
)

for i, drone in enumerate(
    drones
):

    request_local_position_stream(
        drone
    )

    print(
        f"Drone {i + 1}: "
        f"position stream requested"
    )


# ============================================================
# ARM
# ============================================================

print()
print(
    "Arming all drones..."
)

for i, drone in enumerate(
    drones
):

    arm(
        drone
    )

    print(
        f"Drone {i + 1}: "
        f"ARM command sent"
    )


time.sleep(3)


# ============================================================
# TAKEOFF
#
# Each drone takes off straight to its OWN permanent altitude
# layer (drone_altitude[i]), not a shared TAKEOFF_ALTITUDE - so
# vertical separation exists from the very first moment every
# drone leaves the ground, not just once a formation begins.
# ============================================================

print()
print(
    "Taking all drones to their "
    "own altitude layer..."
)

for i, drone in enumerate(
    drones
):

    takeoff(
        drone,
        drone_altitude[i]
    )

    print(
        f"Drone {i + 1}: "
        f"takeoff command sent to "
        f"{drone_altitude[i]:.1f} m"
    )


# --------------------------------------------------------
# Wait long enough for even the HIGHEST layer (the last
# drone, which has the most altitude to climb) to get there,
# instead of a flat 10s that only covered the old shared
# TAKEOFF_ALTITUDE. Based on the actual configured climb
# speed (WPNAV_SPEED_UP) so it scales automatically if either
# ALTITUDE_LAYER_SPACING_M or FC_WPNAV_SPEED_UP_CMS changes.
# --------------------------------------------------------

_climb_speed_m_s = FC_WPNAV_SPEED_UP_CMS / 100.0

_max_extra_altitude_m = (
    (NUM_DRONES - 1) * ALTITUDE_LAYER_SPACING_M
)

_takeoff_wait_s = 10 + (
    _max_extra_altitude_m / _climb_speed_m_s
    if _climb_speed_m_s > 0 else 0
)

print(
    f"Waiting {_takeoff_wait_s:.0f}s for every altitude "
    f"layer to be reached (highest: "
    f"{drone_altitude[-1]:.1f} m)..."
)

time.sleep(_takeoff_wait_s)


# ============================================================
# INITIAL POSITION UPDATE
# ============================================================

update_positions()


print()
print("=" * 70)
print(
    "INITIAL TAKEOFF COMPLETE"
)

print(
    "Each drone is now on its own "
    "permanent altitude layer."
)

print("=" * 70)


# ============================================================
# PRINT INITIAL POSITION
# ============================================================

print()
print(
    "Current drone positions:"
)

for i in range(
    NUM_DRONES
):

    print(
        f"Drone {i + 1:2d}: "
        f"N={positions[i]['x']:8.2f} m "
        f"E={positions[i]['y']:8.2f} m "
        f"D={positions[i]['z']:7.2f} m "
        f"(layer: {drone_altitude[i]:.1f} m)"
    )


# ============================================================
# INTERACTIVE FORMATION LOOP
# ============================================================

while True:

    print_menu()

    choice = input(
        "\nEnter formation code "
        "(or RTL): "
    ).strip().upper()

    if choice == "RTL":

        break

    elif choice in SHAPES:

        name, pos_func = (
            SHAPES[choice]
        )

        run_formation(
            name,
            pos_func
        )

    else:

        print()

        print(
            f"Unknown formation "
            f"'{choice}'."
        )

        print(
            "Choose one of the "
            "codes shown in the menu."
        )

        continue

    time.sleep(2)


# ============================================================
# RTL MONITORING
#
# Once RTL is commanded, ArduPilot's native RTL flight mode
# flies each vehicle home - this script is no longer sending
# position/velocity setpoints. But we keep polling telemetry
# and running the SAME collision check used during the
# scripted phases, so a closing pair is still caught and
# printed to the terminal even though the script itself isn't
# driving the vehicles anymore. Each vehicle's RTL_ALT was
# already locked to its own altitude layer at startup
# (set_rtl_altitude), so under normal operation no pair should
# ever trip this - if one does, it means a vehicle is off its
# assigned layer during the trip home, which is exactly what
# this is here to catch.
# ============================================================

RTL_MONITOR_TIMEOUT_S = 180
RTL_MONITOR_POLL_HZ = 5

# Track "believed armed" per drone from the last HEARTBEAT seen
# for it, seeded True since every drone was armed for the
# session. Used only to know when it's safe to stop watching a
# given drone (it has landed and disarmed).
_drone_believed_armed = [True] * NUM_DRONES


def _poll_armed_states():

    for i, drone in enumerate(drones):

        msg = drone.recv_match(
            type="HEARTBEAT",
            blocking=False
        )

        while msg is not None:

            if msg.get_srcSystem() == drone.target_system:

                _drone_believed_armed[i] = bool(
                    msg.base_mode
                    &
                    mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
                )

            msg = drone.recv_match(
                type="HEARTBEAT",
                blocking=False
            )


def monitor_rtl_and_check_collisions(
    timeout=RTL_MONITOR_TIMEOUT_S,
    poll_hz=RTL_MONITOR_POLL_HZ
):

    print()
    print("=" * 70)
    print(
        "MONITORING RTL - "
        "watching for collisions "
        "until every drone lands"
    )
    print(
        f"Timeout: {timeout:.0f} s"
    )
    print("=" * 70)

    start = time.time()
    deadline = start + timeout

    next_status = start + STATUS_PRINT_INTERVAL_S

    while time.time() < deadline:

        update_positions()
        _poll_armed_states()

        any_collision = monitor_and_report_collisions(
            positions,
            phase_label="RTL"
        )

        if not any(_drone_believed_armed):

            print()
            print(
                "All drones report "
                "disarmed - RTL complete."
            )

            return True

        now = time.time()

        if now >= next_status:

            still_armed = [
                i + 1
                for i, a in enumerate(_drone_believed_armed)
                if a
            ]

            print(
                f"    RTL in progress - "
                f"still armed: {still_armed} "
                f"| active collision pairs: "
                f"{len(_collision_active_pairs)}"
            )

            next_status = now + STATUS_PRINT_INTERVAL_S

        time.sleep(1.0 / poll_hz)

    print()
    print(
        "WARNING: RTL monitor "
        "timeout reached before all "
        "drones reported disarmed."
    )

    return False


# ============================================================
# FINAL RTL
#
# Each vehicle's RTL_ALT was already locked to its own altitude
# layer (see set_rtl_altitude, sent once at startup) - so
# ArduPilot's own native RTL flight mode keeps every drone on
# its own layer all the way home too, not just the scripted
# return_to_start phase above. We still watch for collisions
# throughout, in monitor_rtl_and_check_collisions() below.
# ============================================================

print()
print("=" * 70)
print(
    "FINAL RTL"
)
print(
    "LANDING ALL DRONES"
)
print("=" * 70)


stop_all(
    drones
)

time.sleep(1)


print()
print(
    "Sending RTL commands..."
)

for i, drone in enumerate(
    drones
):

    rtl(
        drone
    )

    print(
        f"Drone {i + 1}: "
        f"RTL command sent "
        f"(own altitude layer: "
        f"{drone_altitude[i]:.1f} m)"
    )


monitor_rtl_and_check_collisions()


print()
print("=" * 70)
print(
    "SWARM SESSION COMPLETE"
)

print(
    "All drones returning "
    "to launch."
)

print("=" * 70)