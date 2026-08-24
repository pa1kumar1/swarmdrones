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
    "udp:127.0.0.1:14740"
]

TAKEOFF_ALTITUDE = 10          # meters
UPDATE_RATE_HZ = 5             # setpoint update rate

# ------------------------------------------------------------
# SHAPE SETTINGS
#
# Every shape (including the plain circle) is traced using the
# SAME approach: a continuous parametric curve (x(theta), y(theta))
# is walked once, at a constant angular rate, over exactly one
# period. Because duration == period, the loop naturally ends
# after one full lap - there is no modulo wraparound, so there
# is no direction "jump" at the end. The group simply stops.
# ------------------------------------------------------------

SHAPE_DURATION = 30    # seconds - how long each pattern runs
SHAPE_PERIOD = 30      # seconds - time for exactly one lap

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
    vz
):

    """
    vx = North velocity
    vy = East velocity
    vz = Down velocity

    Negative vz = climb
    Positive vz = descend
    """

    vehicle.mav.set_position_target_local_ned_send(
        0,
        vehicle.target_system,
        vehicle.target_component,
        mavutil.mavlink.MAV_FRAME_LOCAL_NED,
        0b0000111111000111,
        0,
        0,
        0,
        vx,
        vy,
        vz,
        0,
        0,
        0,
        0,
        0
    )


def stop_all(drones):

    for drone in drones:
        send_velocity(
            drone,
            0,
            0,
            0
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
# INDIVIDUAL CIRCLE  (this is the "base" pattern - every other
# shape below is traced using this exact same technique: walk a
# continuous parametric curve at a constant angular rate for one
# full period, sending the whole group the same velocity vector
# each tick.)
# ============================================================

INDIV_CIRCLE_RADIUS = 10
INDIV_CIRCLE_PERIOD = SHAPE_PERIOD
INDIV_CIRCLE_DURATION = SHAPE_DURATION


def run_individual_circles(
    duration=INDIV_CIRCLE_DURATION
):

    print(
        f"\nStarting Circle "
        f"for {duration} seconds..."
    )

    angular_speed = (
        2
        *
        math.pi
        /
        INDIV_CIRCLE_PERIOD
    )

    tangential_speed = (
        angular_speed
        *
        INDIV_CIRCLE_RADIUS
    )

    update_period = (
        1.0 / UPDATE_RATE_HZ
    )

    steps = int(
        duration
        *
        UPDATE_RATE_HZ
    )

    start_time = time.time()

    for step in range(steps):

        t = (
            time.time()
            -
            start_time
        )

        theta = (
            angular_speed * t
        )

        vx = (
            -tangential_speed
            *
            math.sin(theta)
        )

        vy = (
            tangential_speed
            *
            math.cos(theta)
        )

        update_positions()

        for i in range(NUM_DRONES):

            send_velocity(
                drones[i],
                vx,
                vy,
                0
            )

        time.sleep(
            update_period
        )

    stop_all(drones)

    print(
        "Circle complete."
    )


# ============================================================
# SHAPE DEFINITIONS
#
# Each shape is a smooth, continuous parametric curve
# (x(theta), y(theta)) - no straight-line vertices, so there is
# never a sudden change of direction the way the old
# polygon-outline shapes had. All 19 are built the same way the
# circle above is built: constant angular rate, one lap.
# ============================================================

def _epicycloid(theta, k, radius=8.0):

    """
    A rounded, k-lobed flower/gear shape. Purely trig-based,
    so it is smooth (infinitely differentiable) everywhere -
    no sharp corners, no singular velocity spikes.
    """

    x = (
        radius * math.cos(theta)
        +
        (radius / k) * math.cos(k * theta)
    )

    y = (
        radius * math.sin(theta)
        -
        (radius / k) * math.sin(k * theta)
    )

    return x, y


def _rose(theta, petal_k, radius=10.0):

    r = radius * math.cos(petal_k * theta)

    x = r * math.cos(theta)
    y = r * math.sin(theta)

    return x, y


def _ellipse(theta, a, b):

    return (
        a * math.cos(theta),
        b * math.sin(theta)
    )


def _lemniscate(theta, a=10.0):

    denom = (
        1.0
        +
        math.sin(theta) ** 2
    )

    x = (
        a * math.cos(theta)
        /
        denom
    )

    y = (
        a * math.sin(theta) * math.cos(theta)
        /
        denom
    )

    return x, y


def _cardioid(theta, a=10.0, b=5.0):

    r = a + b * math.cos(theta)

    return (
        r * math.cos(theta),
        r * math.sin(theta)
    )


def _limacon(theta, a=5.0, b=10.0):

    r = a + b * math.cos(theta)

    return (
        r * math.cos(theta),
        r * math.sin(theta)
    )


def _lissajous(theta, freq_x, freq_y, amp=10.0, phase=0.0):

    x = amp * math.sin(freq_x * theta + phase)
    y = amp * math.sin(freq_y * theta)

    return x, y


SHAPES = OrderedDict([

    ("A", ("Trefoil",     lambda th: _epicycloid(th, 2))),
    ("B", ("Quatrefoil",  lambda th: _epicycloid(th, 3))),
    ("D", ("Cinquefoil",  lambda th: _epicycloid(th, 4))),
    ("E", ("Sixfoil",     lambda th: _epicycloid(th, 5))),
    ("F", ("Sevenfoil",   lambda th: _epicycloid(th, 6))),
    ("G", ("Eightfoil",   lambda th: _epicycloid(th, 7))),
    ("H", ("Ninefoil",    lambda th: _epicycloid(th, 8))),

    ("I", ("Rose (4 petal)",  lambda th: _rose(th, 2))),
    ("J", ("Rose (3 petal)",  lambda th: _rose(th, 3))),
    ("K", ("Rose (8 petal)",  lambda th: _rose(th, 4))),
    ("L", ("Rose (5 petal)",  lambda th: _rose(th, 5))),
    ("M", ("Rose (12 petal)", lambda th: _rose(th, 6))),

    ("N", ("Ellipse (wide)", lambda th: _ellipse(th, 12, 6))),
    ("O", ("Ellipse (tall)", lambda th: _ellipse(th, 6, 12))),

    ("P", ("Figure-Eight", lambda th: _lemniscate(th))),
    ("Q", ("Cardioid",     lambda th: _cardioid(th))),
    ("S", ("Limacon",      lambda th: _limacon(th))),

    ("T", ("Lissajous 3:2", lambda th: _lissajous(th, 3, 2))),
    ("U", ("Lissajous 5:4", lambda th: _lissajous(th, 5, 4))),
])


def run_shape_pattern(
    name,
    pos_func,
    duration=SHAPE_DURATION,
    period=SHAPE_PERIOD
):

    print(
        f"\nStarting shape: "
        f"{name} "
        f"({duration}s)..."
    )

    angular_speed = (
        2
        *
        math.pi
        /
        period
    )

    # Small step used only to measure the curve's local slope
    # (central difference) - this is what turns the shape into
    # a smooth velocity command, the same way sin/cos derivatives
    # give the circle its velocity.
    h = 1e-3

    update_period = (
        1.0 / UPDATE_RATE_HZ
    )

    steps = int(
        duration
        *
        UPDATE_RATE_HZ
    )

    start_time = time.time()

    for step in range(steps):

        t = (
            time.time()
            -
            start_time
        )

        theta = (
            angular_speed * t
        )

        x1, y1 = pos_func(theta - h)
        x2, y2 = pos_func(theta + h)

        dx_dtheta = (x2 - x1) / (2 * h)
        dy_dtheta = (y2 - y1) / (2 * h)

        vx = dx_dtheta * angular_speed
        vy = dy_dtheta * angular_speed

        update_positions()

        for i in range(NUM_DRONES):

            send_velocity(
                drones[i],
                vx,
                vy,
                0
            )

        time.sleep(
            update_period
        )

    stop_all(drones)

    print(
        f"Shape '{name}' complete."
    )


# ============================================================
# MENU
# ============================================================

def print_menu():

    print("\n" + "=" * 70)

    print(
        f"SWARM SHAPES - "
        f"{NUM_DRONES} DRONES"
    )

    print(
        "Each shape runs once for its set duration, "
        "then holds in place."
    )

    print("=" * 70)

    print(
        "  C - Circle"
    )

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
# INTERACTIVE SHAPE LOOP
# ============================================================

while True:

    print_menu()

    choice = input(
        "\nEnter shape letter "
        "(or RTL): "
    ).strip().upper()

    # --------------------------------------------------------
    # EXIT / RTL
    # --------------------------------------------------------

    if choice == "RTL":

        break

    # --------------------------------------------------------
    # CIRCLE
    # --------------------------------------------------------

    elif choice == "C":

        run_individual_circles()

    # --------------------------------------------------------
    # SHAPE
    # --------------------------------------------------------

    elif choice in SHAPES:

        name, pos_func = (
            SHAPES[choice]
        )

        run_shape_pattern(
            name,
            pos_func
        )

    # --------------------------------------------------------
    # INVALID INPUT
    # --------------------------------------------------------

    else:

        print(
            f"\nUnknown shape "
            f"'{choice}'. "
            f"Pick one of the letters shown."
        )

        continue

    # Small pause before next shape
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