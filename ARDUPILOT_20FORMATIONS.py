from pymavlink import mavutil
import time
import math
from collections import OrderedDict


# ============================================================
# CONFIGURATION
# ============================================================

DRONE_CONNECTIONS = [
    "udp:127.0.0.1:14550",
    "udp:127.0.0.1:14560",
    "udp:127.0.0.1:14570",
    "udp:127.0.0.1:14580",
    "udp:127.0.0.1:14590",
    "udp:127.0.0.1:14600",
    "udp:127.0.0.1:14610",
    "udp:127.0.0.1:14620",
    "udp:127.0.0.1:14630",
    "udp:127.0.0.1:14640",
    "udp:127.0.0.1:14650",
    "udp:127.0.0.1:14660",
    "udp:127.0.0.1:14670",
    "udp:127.0.0.1:14680",
    "udp:127.0.0.1:14690",
    "udp:127.0.0.1:14700",
    "udp:127.0.0.1:14710",
    "udp:127.0.0.1:14720",
    "udp:127.0.0.1:14730",
    "udp:127.0.0.1:14740", 
    "udp:127.0.0.1:14750",
    "udp:127.0.0.1:14760",
    "udp:127.0.0.1:14770",
    "udp:127.0.0.1:14780",
    "udp:127.0.0.1:14790",
    "udp:127.0.0.1:14800",
    "udp:127.0.0.1:14810",
    "udp:127.0.0.1:14820",
    "udp:127.0.0.1:14830",
    "udp:127.0.0.1:14840"
]

TAKEOFF_ALTITUDE = 10          # meters
UPDATE_RATE_HZ = 5             # setpoint update rate

# ------------------------------------------------------------
# DYNAMIC FORMATION SETTINGS
#
# Each of the 20 drones is given its OWN point on the shape's
# outline, spaced EQUALLY BY ARC LENGTH (not by angle) so that
# neighbouring drones truly sit ~TARGET_SPACING_M apart, even
# on non-circular / non-convex shapes.
#
# Every formation now runs in three simple, sequential steps:
#   1. Fly to the shape and settle into it.
#   2. Hold that shape in place for HOLD_DURATION seconds.
#   3. Fly back to each drone's own original takeoff point.
# There is no more continuous spinning - the shape is static
# once formed, and heading is pinned to FRONT_HEADING_RAD the
# entire time so the drones never yaw around while flying.
# ------------------------------------------------------------

TARGET_SPACING_M = 5.0   # desired distance between neighbouring drones
HOLD_DURATION = 10        # seconds to hold the formed shape before returning
FORMATION_KP = 0.5                 # position correction gain
FORMATION_MAX_CORRECTION = 3.0     # m/s cap on the correction term

FORMATION_SETTLE_TIMEOUT = 25      # seconds - max time allowed to reach the
                                    # formation points before holding anyway
FORMATION_SETTLE_TOLERANCE_M = 3.0  # every drone must be within this many
                                     # meters of its own formation point
                                     # before the hold phase begins

RETURN_TIMEOUT = 25         # seconds - max time allowed to fly back to the
                             # original takeoff point
RETURN_TOLERANCE_M = 3.0    # every drone must be within this many meters of
                             # its own takeoff point to count as "returned"

FRONT_HEADING_RAD = 0.0     # heading (yaw) held constant at all times, in
                             # every phase of every formation - 0 = North.
                             # Change this if you want "front" to mean a
                             # different fixed compass direction.

SAFETY_MIN_SEPARATION_M = 8.0   # some shapes (e.g. Figure-Eight) legitimately
                                 # cross themselves, which can put two
                                 # different drones' target points right on
                                 # top of each other. Any pair closer than
                                 # this gets vertically separated instead.
SAFETY_ALT_SPLIT_M = 6.0        # vertical clearance applied in that case

POSITION_STREAM_HZ = 10
GLOBAL_POSITION_STREAM_HZ = 2

NUM_DRONES = len(DRONE_CONNECTIONS)


# ============================================================
# CONNECT TO ALL DRONES
# ============================================================

drones = []
seen_sysids = set()

for i, connection in enumerate(DRONE_CONNECTIONS):

    print(f"\nConnecting to Drone {i + 1}")
    print(f"Connection: {connection}")

    vehicle = mavutil.mavlink_connection(connection)

    sysid = None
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
                f"  Got duplicate sysid {candidate_sysid} on "
                f"{connection} - waiting for a different one..."
            )

            continue

        sysid = candidate_sysid
        break

    if sysid is None:

        raise RuntimeError(
            f"Could not get a unique sysid on {connection} after 15s. "
            f"Multiple SITL instances may be broadcasting to the same "
            f"port/sysid. Fix the SITL launch."
        )

    vehicle.target_system = sysid
    vehicle.target_component = msg.get_srcComponent()

    seen_sysids.add(sysid)

    print(
        f"Drone {i + 1} connected "
        f"(System ID: {sysid})"
    )

    drones.append(vehicle)


print(
    f"\nAll {len(drones)} drones connected "
    f"with unique sysids: {sorted(seen_sysids)}"
)


# ============================================================
# WORLD-FRAME ALIGNMENT
# ============================================================

def request_global_position_stream(
    vehicle,
    rate_hz=GLOBAL_POSITION_STREAM_HZ
):

    interval_us = int(1e6 / rate_hz)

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


def get_global_lat_lon(vehicle, timeout=10):

    deadline = time.time() + timeout

    while time.time() < deadline:

        msg = vehicle.recv_match(
            type="GLOBAL_POSITION_INT",
            blocking=True,
            timeout=2
        )

        if msg is not None:
            return msg.lat / 1e7, msg.lon / 1e7

    raise RuntimeError(
        "Did not receive GLOBAL_POSITION_INT in time."
    )


def latlon_to_local_offset(
    lat,
    lon,
    ref_lat,
    ref_lon
):

    R = 6378137.0

    dlat = math.radians(lat - ref_lat)
    dlon = math.radians(lon - ref_lon)

    north = dlat * R

    east = (
        dlon *
        R *
        math.cos(math.radians(ref_lat))
    )

    return north, east


print(
    "\nDetermining each drone's spawn position..."
)


for drone in drones:
    request_global_position_stream(drone)


drone_latlon = []

for i, drone in enumerate(drones):

    lat, lon = get_global_lat_lon(drone)

    drone_latlon.append((lat, lon))

    print(
        f"Drone {i + 1} spawn GPS: "
        f"{lat:.7f}, {lon:.7f}"
    )


REF_LAT, REF_LON = drone_latlon[0]


# ------------------------------------------------------------
# Each drone's ORIGINAL HOME POSITION
# relative to Drone 1
# ------------------------------------------------------------

home_offset = [
    latlon_to_local_offset(
        lat,
        lon,
        REF_LAT,
        REF_LON
    )
    for lat, lon in drone_latlon
]


print("\nOriginal spawn offsets:")

for i, (n, e) in enumerate(home_offset):

    print(
        f"  Drone {i + 1}: "
        f"north={n:.2f}m "
        f"east={e:.2f}m "
        f"spread={math.hypot(n, e):.2f}m"
    )


# ============================================================
# MODE / ARM / TAKEOFF
# ============================================================

def set_guided(vehicle):

    mode_mapping = vehicle.mode_mapping()

    if "GUIDED" not in mode_mapping:

        print("GUIDED mode not available")
        return

    guided_mode = mode_mapping["GUIDED"]

    vehicle.mav.set_mode_send(
        vehicle.target_system,
        mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
        guided_mode
    )

    time.sleep(1)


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


def takeoff(vehicle, altitude):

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
# MAVLINK SETPOINT FUNCTIONS
# ============================================================

def send_velocity(
    vehicle,
    vx,
    vy,
    vz,
    yaw=FRONT_HEADING_RAD
):

    """
    vx = North velocity
    vy = East velocity
    vz = Down velocity

    Negative vz = climb
    Positive vz = descend

    yaw is commanded (not ignored) so heading stays pinned to
    FRONT_HEADING_RAD instead of drifting/following velocity.
    yaw_rate is still ignored - we want a fixed heading, not a
    turn rate.
    """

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

    """
    Position + velocity feed-forward.

    x = North
    y = East
    z = Down

    yaw is commanded (not ignored) so heading stays pinned to
    FRONT_HEADING_RAD instead of drifting/following velocity.
    yaw_rate is still ignored - we want a fixed heading, not a
    turn rate.
    """

    vehicle.mav.set_position_target_local_ned_send(
        int(time.time() * 1000) & 0xFFFFFFFF,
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


def stop_all(drones):

    for drone in drones:
        send_velocity(
            drone,
            0,
            0,
            0
        )


def clip(value, limit):

    return max(
        -limit,
        min(limit, value)
    )


# ============================================================
# RTL
# ============================================================

def rtl(vehicle):

    mode_mapping = vehicle.mode_mapping()

    if "RTL" not in mode_mapping:

        print("RTL mode not available")
        return

    rtl_mode = mode_mapping["RTL"]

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

    interval_us = int(1e6 / rate_hz)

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

    for i, drone in enumerate(drones):

        msg = drone.recv_match(
            type="LOCAL_POSITION_NED",
            blocking=False
        )

        n, e = home_offset[i]

        while msg is not None:

            positions[i]["x"] = msg.x + n
            positions[i]["y"] = msg.y + e
            positions[i]["z"] = msg.z

            msg = drone.recv_match(
                type="LOCAL_POSITION_NED",
                blocking=False
            )


# ============================================================
# SHAPE DEFINITIONS  (unit scale - real size is worked out per
# formation so neighbouring drones land ~TARGET_SPACING_M apart)
# ============================================================

def _circle(theta):

    return (
        math.cos(theta),
        math.sin(theta)
    )


def _lemniscate(theta):

    """
    Figure-eight (Bernoulli-style lemniscate variant). Traced
    exactly once, no self-duplication, as theta goes 0 -> 2*pi.
    """

    denom = (
        1.0
        +
        math.sin(theta) ** 2
    )

    x = (
        math.cos(theta)
        /
        denom
    )

    y = (
        math.sin(theta) * math.cos(theta)
        /
        denom
    )

    return x, y


def _regular_polygon(theta, sides, offset=-math.pi / 2):

    """
    Straight-edged regular polygon (triangle, square, pentagon,
    hexagon, ...), traced once as theta goes 0 -> 2*pi. Drones
    end up strung out evenly along the edges, not just parked
    on the corners, because the arc-length engine spaces them
    by distance travelled along the outline, corners included.

    offset rotates the whole polygon; the default puts a vertex
    pointing straight ahead (north / "front").
    """

    edge_pos = (theta / (2 * math.pi)) * sides
    edge_idx = int(edge_pos) % sides
    local_t = edge_pos - int(edge_pos)

    a0 = offset + 2 * math.pi * edge_idx / sides
    a1 = offset + 2 * math.pi * (edge_idx + 1) / sides

    x0, y0 = math.cos(a0), math.sin(a0)
    x1, y1 = math.cos(a1), math.sin(a1)

    x = x0 + local_t * (x1 - x0)
    y = y0 + local_t * (y1 - y0)

    return x, y


def _star(theta, points, outer=1.0, inner=0.45, offset=-math.pi / 2):

    """
    Classic N-pointed star outline: alternating outer/inner
    vertices connected by straight edges, traced once as theta
    goes 0 -> 2*pi.
    """

    n = points * 2

    def vertex(k):
        ang = offset + 2 * math.pi * k / n
        rad = outer if k % 2 == 0 else inner
        return (rad * math.cos(ang), rad * math.sin(ang))

    edge_pos = (theta / (2 * math.pi)) * n
    edge_idx = int(edge_pos) % n
    local_t = edge_pos - int(edge_pos)

    x0, y0 = vertex(edge_idx)
    x1, y1 = vertex(edge_idx + 1)

    x = x0 + local_t * (x1 - x0)
    y = y0 + local_t * (y1 - y0)

    return x, y


SHAPES = OrderedDict([

    ("C", ("Circle",       lambda th: _circle(th))),
    ("8", ("Figure-Eight", lambda th: _lemniscate(th))),

    ("T", ("Triangle",  lambda th: _regular_polygon(th, 3))),
    ("Q", ("Square",    lambda th: _regular_polygon(th, 4, offset=math.pi / 4))),
    ("D", ("Diamond",   lambda th: _regular_polygon(th, 4, offset=0.0))),
    ("P", ("Pentagon",  lambda th: _regular_polygon(th, 5))),
    ("H", ("Hexagon",   lambda th: _regular_polygon(th, 6))),
    ("N", ("Heptagon",  lambda th: _regular_polygon(th, 7))),
    ("O", ("Octagon",   lambda th: _regular_polygon(th, 8))),

    ("S", ("Star",       lambda th: _star(th, 5))),
])


# ============================================================
# FORMATION ENGINE
#
# 1. Sample the shape at NUM_DRONES points spaced EQUALLY BY
#    ARC LENGTH along the outline (not equal angle) - drone i
#    always owns sample point i. This is what actually makes
#    neighbouring drones land ~TARGET_SPACING_M apart, since
#    equal-angle steps bunch up on non-circular shapes.
# 2. The shape is scaled up/down so total perimeter equals
#    TARGET_SPACING_M * NUM_DRONES.
# 3. Every formation runs in three sequential steps:
#      a. fly_to_initial_points - get every drone to its own
#         point on the shape and settle there.
#      b. hold_formation        - hold that exact shape for
#         HOLD_DURATION seconds.
#      c. return_to_start       - fly every drone back to its
#         own original takeoff point.
#    Heading is pinned to FRONT_HEADING_RAD throughout all
#    three steps - the swarm never yaws.
# ============================================================

def _arclength_table(pos_func, samples=2000):

    """
    Fine-sampled cumulative arc length table around the shape,
    unit scale (theta in [0, 2*pi]).
    """

    thetas = [
        2 * math.pi * k / samples
        for k in range(samples + 1)
    ]

    pts = [pos_func(th) for th in thetas]

    cum = [0.0]

    for k in range(1, samples + 1):

        d = math.hypot(
            pts[k][0] - pts[k - 1][0],
            pts[k][1] - pts[k - 1][1]
        )

        cum.append(cum[-1] + d)

    return thetas, cum


def _equal_arclength_thetas(pos_func, n, samples=2000):

    """
    Returns n theta values such that consecutive points on the
    curve pos_func(theta) are equally spaced BY ARC LENGTH
    (not by angle), plus the total (unit-scale) perimeter.
    """

    thetas, cum = _arclength_table(pos_func, samples)

    perimeter = max(cum[-1], 1e-6)

    result = []
    j = 0

    for i in range(n):

        target = perimeter * i / n

        while j < samples - 1 and cum[j + 1] < target:
            j += 1

        seg_len = cum[j + 1] - cum[j]

        frac = (
            0.0
            if seg_len < 1e-9
            else (target - cum[j]) / seg_len
        )

        theta = (
            thetas[j]
            +
            frac * (thetas[j + 1] - thetas[j])
        )

        result.append(theta)

    return result, perimeter


def _resolve_close_pairs(
    drone_points,
    min_sep=SAFETY_MIN_SEPARATION_M,
    alt_split=SAFETY_ALT_SPLIT_M
):

    """
    Some shapes legitimately cross themselves (a figure-eight
    has exactly one self-intersection at its centre). When that
    happens, two different drones can end up assigned to the
    same physical (x, y) point - a real collision risk, not
    just a cosmetic issue.

    This does a single pass over every pair of drone points and,
    for any pair closer than `min_sep`, gives the second drone a
    vertical offset (+/- alt_split/2 relative to the first) so
    they pass through that spot at different altitudes instead
    of colliding. Returns a list of per-drone altitude offsets
    (0.0 for drones that don't need one).
    """

    n = len(drone_points)
    z_offsets = [0.0] * n
    already_offset = [False] * n

    for i in range(n):

        for j in range(i + 1, n):

            if already_offset[j]:
                continue

            x1, y1 = drone_points[i]
            x2, y2 = drone_points[j]

            if math.hypot(x1 - x2, y1 - y2) < min_sep:

                z_offsets[j] = (
                    alt_split
                    if z_offsets[i] <= 0
                    else -alt_split
                )

                already_offset[j] = True

    return z_offsets


def fly_to_initial_points(
    name,
    drone_points,
    center_x,
    center_y,
    center_z,
    z_offsets=None,
    timeout=FORMATION_SETTLE_TIMEOUT,
    tolerance=FORMATION_SETTLE_TOLERANCE_M
):

    """
    PHASE 1 of every formation: get every drone to its own
    point on the shape and settle there before we start
    treating the formation as "done".

    z_offsets (optional, meters, one per drone) shifts a
    specific drone above/below center_z - used to keep drones
    apart on shapes that cross themselves (see
    _resolve_close_pairs).
    """

    if z_offsets is None:
        z_offsets = [0.0] * NUM_DRONES

    print(
        f"  Moving to initial '{name}' formation points "
        f"(up to {timeout}s)..."
    )

    deadline = time.time() + timeout
    update_period = 1.0 / UPDATE_RATE_HZ

    worst_error = 0.0

    while time.time() < deadline:

        update_positions()

        worst_error = 0.0

        for i in range(NUM_DRONES):

            x0, y0 = drone_points[i]

            desired_world_x = center_x + x0
            desired_world_y = center_y + y0
            desired_world_z = center_z + z_offsets[i]

            error_x = (
                desired_world_x
                -
                positions[i]["x"]
            )

            error_y = (
                desired_world_y
                -
                positions[i]["y"]
            )

            error_z = (
                desired_world_z
                -
                positions[i]["z"]
            )

            worst_error = max(
                worst_error,
                math.hypot(error_x, error_y)
            )

            # Pure position hold - no rotation, no tangential
            # feed-forward, just fly to the static point.
            vx = clip(
                FORMATION_KP * error_x,
                FORMATION_MAX_CORRECTION
            )

            vy = clip(
                FORMATION_KP * error_y,
                FORMATION_MAX_CORRECTION
            )

            vz = clip(
                FORMATION_KP * error_z,
                FORMATION_MAX_CORRECTION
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

        if worst_error <= tolerance:

            print(
                f"  All {NUM_DRONES} drones within "
                f"{tolerance:.1f}m of their formation point."
            )

            return True

        time.sleep(update_period)

    print(
        f"  Settle timeout reached - moving on anyway "
        f"(worst remaining error: {worst_error:.1f}m)."
    )

    return False


def hold_formation(
    name,
    drone_points,
    center_x,
    center_y,
    center_z,
    z_offsets=None,
    duration=HOLD_DURATION
):

    """
    PHASE 2 of every formation: hold the exact shape in place
    (position-lock every drone against drift/wind) for
    `duration` seconds. No motion, no rotation - just hold.
    """

    if z_offsets is None:
        z_offsets = [0.0] * NUM_DRONES

    print(
        f"  Holding '{name}' formation for {duration}s..."
    )

    update_period = 1.0 / UPDATE_RATE_HZ
    steps = int(duration * UPDATE_RATE_HZ)

    for _ in range(steps):

        update_positions()

        for i in range(NUM_DRONES):

            x0, y0 = drone_points[i]

            desired_world_x = center_x + x0
            desired_world_y = center_y + y0
            desired_world_z = center_z + z_offsets[i]

            error_x = desired_world_x - positions[i]["x"]
            error_y = desired_world_y - positions[i]["y"]
            error_z = desired_world_z - positions[i]["z"]

            vx = clip(FORMATION_KP * error_x, FORMATION_MAX_CORRECTION)
            vy = clip(FORMATION_KP * error_y, FORMATION_MAX_CORRECTION)
            vz = clip(FORMATION_KP * error_z, FORMATION_MAX_CORRECTION)

            local_x, local_y = world_to_local(
                i,
                desired_world_x,
                desired_world_y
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

        time.sleep(update_period)

    print(
        f"  Hold complete."
    )


def return_to_start(
    name,
    timeout=RETURN_TIMEOUT,
    tolerance=RETURN_TOLERANCE_M
):

    """
    PHASE 3 of every formation: fly every drone back to its own
    original takeoff point (its own home position, at
    TAKEOFF_ALTITUDE), heading still pinned to FRONT_HEADING_RAD.
    """

    print(
        f"  Returning to initial takeoff points "
        f"(up to {timeout}s)..."
    )

    deadline = time.time() + timeout
    update_period = 1.0 / UPDATE_RATE_HZ
    target_z = -TAKEOFF_ALTITUDE

    worst_error = 0.0

    while time.time() < deadline:

        update_positions()

        worst_error = 0.0

        for i in range(NUM_DRONES):

            n, e = home_offset[i]

            error_x = n - positions[i]["x"]
            error_y = e - positions[i]["y"]
            error_z = target_z - positions[i]["z"]

            worst_error = max(
                worst_error,
                math.hypot(error_x, error_y)
            )

            vx = clip(FORMATION_KP * error_x, FORMATION_MAX_CORRECTION)
            vy = clip(FORMATION_KP * error_y, FORMATION_MAX_CORRECTION)
            vz = clip(FORMATION_KP * error_z, FORMATION_MAX_CORRECTION)

            local_x, local_y = world_to_local(i, n, e)

            send_position_velocity(
                drones[i],
                local_x,
                local_y,
                target_z,
                vx,
                vy,
                vz
            )

        if worst_error <= tolerance:

            print(
                f"  All {NUM_DRONES} drones back at their "
                f"initial takeoff point."
            )

            return True

        time.sleep(update_period)

    print(
        f"  Return timeout reached "
        f"(worst remaining error: {worst_error:.1f}m)."
    )

    return False


def run_formation(
    name,
    pos_func,
    target_spacing=TARGET_SPACING_M
):

    print(
        f"\nForming: {name} "
        f"({NUM_DRONES} drones, "
        f"~{target_spacing:.0f}m spacing)..."
    )

    # ----------------------------------------------------
    # ONE FIXED POINT PER DRONE, EQUALLY SPACED BY ARC
    # LENGTH, THEN SCALED SO NEIGHBOURS LAND
    # ~target_spacing APART
    # ----------------------------------------------------

    thetas, perimeter = _equal_arclength_thetas(
        pos_func,
        NUM_DRONES
    )

    target_perimeter = (
        target_spacing * NUM_DRONES
    )

    scale = (
        target_perimeter
        /
        perimeter
    )

    drone_points = []

    for i in range(NUM_DRONES):

        x0, y0 = pos_func(thetas[i])

        drone_points.append(
            (x0 * scale, y0 * scale)
        )

    # ----------------------------------------------------
    # SAFETY PASS: some shapes (Figure-Eight) cross themselves,
    # which can put two drones' target points on top of each
    # other. Give any such pair vertical separation instead.
    # ----------------------------------------------------

    z_offsets = _resolve_close_pairs(drone_points)

    if any(z_offsets):

        print(
            f"  Note: '{name}' crosses itself - "
            f"applying altitude separation to avoid a collision."
        )

    # ----------------------------------------------------
    # FORM AROUND THE SWARM'S CURRENT CENTROID
    # ----------------------------------------------------

    update_positions()

    center_x = (
        sum(p["x"] for p in positions)
        /
        NUM_DRONES
    )

    center_y = (
        sum(p["y"] for p in positions)
        /
        NUM_DRONES
    )

    center_z = (
        sum(p["z"] for p in positions)
        /
        NUM_DRONES
    )

    # ----------------------------------------------------
    # PHASE 1: GET EVERYONE TO THEIR FORMATION POINT
    # ----------------------------------------------------

    fly_to_initial_points(
        name,
        drone_points,
        center_x,
        center_y,
        center_z,
        z_offsets=z_offsets
    )

    # ----------------------------------------------------
    # PHASE 2: HOLD THE FORMED SHAPE FOR HOLD_DURATION
    # ----------------------------------------------------

    hold_formation(
        name,
        drone_points,
        center_x,
        center_y,
        center_z,
        z_offsets=z_offsets
    )

    # ----------------------------------------------------
    # PHASE 3: RETURN EVERYONE TO THEIR INITIAL TAKEOFF POINT
    # ----------------------------------------------------

    return_to_start(name)

    stop_all(drones)

    print(
        f"Formation '{name}' complete."
    )


# ============================================================
# MENU
# ============================================================

def print_menu():

    print("\n" + "=" * 70)

    print(
        f"SWARM FORMATIONS - "
        f"{NUM_DRONES} DRONES, "
        f"~{TARGET_SPACING_M:.0f}m APART"
    )

    print(
        f"Each formation: fly into the shape, hold for "
        f"{HOLD_DURATION}s, then return to the takeoff point. "
        f"Heading stays fixed facing front the whole time."
    )

    print("=" * 70)

    for key, (name, _) in SHAPES.items():

        print(
            f"  {key} - {name}"
        )

    print(
        "  RTL - Return to Launch "
        "(land all drones)"
    )

    print("=" * 70)


# ============================================================
# SET GUIDED MODE
# ============================================================

print(
    "\nSetting GUIDED mode for all drones..."
)

for i, drone in enumerate(drones):

    set_guided(drone)

    print(
        f"Drone {i + 1}: GUIDED mode"
    )


# ============================================================
# START POSITION TELEMETRY
# ============================================================

print(
    "\nRequesting position telemetry..."
)

for i, drone in enumerate(drones):

    request_local_position_stream(
        drone
    )

    print(
        f"Drone {i + 1}: "
        f"LOCAL_POSITION_NED stream requested"
    )


# ============================================================
# ARM ALL DRONES
# ============================================================

print(
    "\nArming all drones..."
)

for i, drone in enumerate(drones):

    arm(drone)

    print(
        f"Drone {i + 1}: ARM command sent"
    )

time.sleep(3)


# ============================================================
# TAKEOFF ALL DRONES
# ============================================================

print(
    f"\nTaking all drones to "
    f"{TAKEOFF_ALTITUDE} meters..."
)

for i, drone in enumerate(drones):

    takeoff(
        drone,
        TAKEOFF_ALTITUDE
    )

    print(
        f"Drone {i + 1}: "
        f"Takeoff command sent"
    )

time.sleep(10)


# ============================================================
# CONFIRM INITIAL POSITION
# ============================================================

update_positions()

print("\n")
print("=" * 70)
print(
    "INITIAL TAKEOFF COMPLETE"
)
print(
    f"All drones should now be at "
    f"{TAKEOFF_ALTITUDE}m."
)
print("=" * 70)


# ============================================================
# INTERACTIVE FORMATION LOOP
# ============================================================

while True:

    print_menu()

    choice = input(
        "\nEnter formation letter "
        "(or RTL): "
    ).strip().upper()

    # --------------------------------------------------------
    # EXIT / RTL
    # --------------------------------------------------------

    if choice == "RTL":

        break

    # --------------------------------------------------------
    # FORMATION
    # --------------------------------------------------------

    elif choice in SHAPES:

        name, pos_func = (
            SHAPES[choice]
        )

        run_formation(
            name,
            pos_func
        )

    # --------------------------------------------------------
    # INVALID INPUT
    # --------------------------------------------------------

    else:

        print(
            f"\nUnknown formation "
            f"'{choice}'. "
            f"Pick one of the letters shown."
        )

        continue

    # Small pause before next formation
    time.sleep(2)


# ============================================================
# FINAL RTL
# ============================================================

print("\n")
print("=" * 70)
print(
    "FINAL RTL - LANDING ALL DRONES"
)
print("=" * 70)


print(
    "\nSending all drones to RTL..."
)

for i, drone in enumerate(drones):

    rtl(drone)

    print(
        f"Drone {i + 1}: "
        f"RTL command sent"
    )


print("\n")
print("=" * 70)
print(
    "SWARM SESSION COMPLETE"
)
print(
    "All drones returning to launch."
)
print("=" * 70)