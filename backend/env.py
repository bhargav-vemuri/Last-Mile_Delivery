import random
import time
import numpy as np
from typing import Dict
from services.osrm import get_route

# ---------------------------------------------------------------------------
# Named constants — avoids magic numbers scattered throughout the code
# ---------------------------------------------------------------------------
ORDER_TYPES       = ["food", "parcel", "medical"]
ORDER_TYPE_COLORS = {"food": "🍔", "parcel": "📦", "medical": "💊"}

# Simulation behaviour knobs
WEATHER_SPAWN_CHANCE  = 0.05   # probability per tick that a new weather zone appears
ORDER_SPAWN_CHANCE    = 0.15   # probability per tick that a new order is generated
CANCEL_CHANCE         = 0.005  # probability per tick that an active order is disrupted
MAX_WEATHER_ZONES     = 3
MAX_ORDERS            = 30

# Movement / physics
BASE_SPEED           = 2.5    # route-points per tick under clear/no-traffic conditions
RAIN_SPEED_MULT      = 0.6
STORM_SPEED_MULT     = 0.3
CONGESTION_RADIUS    = 0.002  # degrees — used to detect nearby drivers
NEARBY_DRIVER_RADIUS = 0.005  # degrees — used for state congestion feature

# Reward values
REWARD_PICKUP         =  15.0
REWARD_DELIVERY       =  50.0
REWARD_DELAY_PER_TICK =  -0.2
REWARD_CONGESTION     =  -2.0
REWARD_STORM_STALL    =  -3.0
REWARD_ROUTE_FAIL     = -10.0

STORM_STALL_CHANCE = 0.7  # probability of stalling each tick when in a storm

# Weather zone config
WEATHER_ZONE_MIN_TICKS = 30
WEATHER_ZONE_MAX_TICKS = 80
WEATHER_ZONE_MIN_RADIUS = 0.02
WEATHER_ZONE_MAX_RADIUS = 0.05

# Traffic jam config
TRAFFIC_SPAWN_CHANCE    = 0.08
TRAFFIC_JAM_RADIUS      = 0.012
TRAFFIC_JAM_MIN_TICKS   = 15
TRAFFIC_JAM_MAX_TICKS   = 40
TRAFFIC_JAM_MIN_PENALTY = 0.3
TRAFFIC_JAM_MAX_PENALTY = 0.7

# Normalisation factor for state space
STATE_LAT_LON_NORM = 0.1


class DeliveryEnv:
    def __init__(self, n_drivers: int = 5, center_lat: float = 17.3850, center_lon: float = 78.4867):
        self.center_lat = center_lat
        self.center_lon = center_lon
        self.n_drivers  = n_drivers
        self.reset()

    # ------------------------------------------------------------------
    def reset(self):
        self.drivers = [
            {
                "id":              f"D{i}",
                "name":            f"Driver {i}",
                "lat":             self.center_lat + (random.random() - 0.5) * 0.05,
                "lon":             self.center_lon + (random.random() - 0.5) * 0.05,
                "status":          "idle",
                "target_id":       None,
                "route":           [],
                "eta":             0,
                "reroute_cooldown": 0,
                "picked_flag":     0,
                "deliveries_done": 0,
                "total_reward":    0.0,
            }
            for i in range(1, self.n_drivers + 1)
        ]
        self.orders            = []
        self.tick              = 0
        self.weather_zones     = []
        self.traffic_jams      = []
        self.chaos_log         = ["🚀 Environment initialized. Simulation ready."]
        self.delivery_ticks    = []     # tick-count per completed delivery
        self.reschedule_events = []     # per-tick reschedule notifications for the UI
        return self._get_global_state()

    # ------------------------------------------------------------------
    def _get_global_state(self) -> dict:
        return {
            "tick":               self.tick,
            "weather_zones":      self.weather_zones,
            "traffic_jams":       self.traffic_jams,
            "drivers":            self.drivers,
            "orders":             self.orders,
            "chaos_log":          self.chaos_log[-50:],
            "reschedule_events":  self.reschedule_events[-10:],
        }

    # ------------------------------------------------------------------
    def _get_agent_state(self, driver_idx: int, order: dict) -> np.ndarray:
        driver = self.drivers[driver_idx]

        # Local traffic penalty
        local_traffic = 0.0
        for jam in self.traffic_jams:
            dist = ((driver["lat"] - jam["lat"]) ** 2 + (driver["lon"] - jam["lon"]) ** 2) ** 0.5
            if dist < jam["radius"]:
                local_traffic = max(local_traffic, jam["penalty"])

        # Driver congestion (nearby_count / 3, capped at 1)
        nearby_count = sum(
            1 for j, other in enumerate(self.drivers)
            if j != driver_idx and
            ((driver["lat"] - other["lat"]) ** 2 + (driver["lon"] - other["lon"]) ** 2) ** 0.5 < NEARBY_DRIVER_RADIUS
        )
        congestion_val = min(nearby_count / 3.0, 1.0)

        # Local weather severity
        local_weather = 0.0
        for w in self.weather_zones:
            dist = ((driver["lat"] - w["lat"]) ** 2 + (driver["lon"] - w["lon"]) ** 2) ** 0.5
            if dist < w["radius"]:
                local_weather = max(local_weather, float(w["type"]))

        target_lat = order["pickup"]["lat"]  if driver["picked_flag"] == 0 else order["dropoff"]["lat"]
        target_lon = order["pickup"]["lon"]  if driver["picked_flag"] == 0 else order["dropoff"]["lon"]

        return np.array([
            (target_lat - driver["lat"]) / STATE_LAT_LON_NORM,
            (target_lon - driver["lon"]) / STATE_LAT_LON_NORM,
            local_traffic,
            local_weather,
            congestion_val,
            float(driver["picked_flag"]),
        ], dtype=np.float32)

    # ------------------------------------------------------------------
    async def step(self, actions: Dict[int, int]):
        """Advance the simulation by one tick. async because it calls get_route."""
        self.tick += 1
        rewards: Dict[int, float] = {}
        self.reschedule_events = []

        # 1. Dynamic environment updates (weather, traffic)
        self._update_chaos()

        # 2. Process driver-order assignments chosen by the agent
        for order_idx, driver_idx in actions.items():
            order  = self.orders[order_idx]
            driver = self.drivers[driver_idx]

            if driver["status"] != "idle":
                continue

            driver["status"]    = "busy"
            driver["target_id"] = order["id"]
            driver["picked_flag"] = 0
            order["status"]     = "assigned"
            order["assign_tick"] = self.tick

            route_data = await get_route(
                driver["lat"], driver["lon"],
                order["pickup"]["lat"], order["pickup"]["lon"]
            )
            if route_data:
                driver["route"] = route_data["geometry"]
                driver["eta"]   = route_data["duration"]
                if route_data.get("fallback"):
                    self.chaos_log.append(
                        f"⚠️ OSRM Fail: Driver {driver['id']} using fallback to {order['id']}"
                    )
                else:
                    emoji = ORDER_TYPE_COLORS.get(order.get("order_type", "parcel"), "📦")
                    self.chaos_log.append(
                        f"✅ Assigned: {driver['name']} → {emoji} Order {order['id']} ({order.get('order_type','parcel')})"
                    )
            else:
                rewards[driver_idx]   = REWARD_ROUTE_FAIL
                driver["status"]      = "idle"
                order["status"]       = "pending"

        # 3. Move all busy drivers along their routes
        for i, driver in enumerate(self.drivers):
            if driver["status"] == "busy":
                order = next((o for o in self.orders if o["id"] == driver["target_id"]), None)
                if not order:
                    continue
                reward = await self._move_driver(i, driver, order)
                if reward != 0:
                    rewards[i] = rewards.get(i, 0) + reward
                    driver["total_reward"] = driver.get("total_reward", 0) + reward

        # 4. Randomly spawn new orders
        self._generate_orders()

        # 5. Handle random order disruptions / rescheduling
        self._handle_disruptions()

        return self._get_global_state(), rewards, False, {}

    # ------------------------------------------------------------------
    def _update_chaos(self):
        """Randomly spawn and expire weather zones and traffic jams."""
        # Weather zones
        if random.random() < WEATHER_SPAWN_CHANCE and len(self.weather_zones) < MAX_WEATHER_ZONES:
            w_type = random.choice([1, 2])
            zone = {
                "id":      f"W{len(self.weather_zones)+1}{self.tick}",
                "lat":     self.center_lat + (random.random() - 0.5) * 0.15,
                "lon":     self.center_lon + (random.random() - 0.5) * 0.15,
                "radius":  random.uniform(WEATHER_ZONE_MIN_RADIUS, WEATHER_ZONE_MAX_RADIUS),
                "type":    w_type,
                "expires": self.tick + random.randint(WEATHER_ZONE_MIN_TICKS, WEATHER_ZONE_MAX_TICKS),
            }
            self.weather_zones.append(zone)
            names = {1: "Rain", 2: "Storm"}
            self.chaos_log.append(
                f"🌦️ {names[w_type]} formed at [{zone['lat']:.3f}, {zone['lon']:.3f}]"
            )

        self.weather_zones = [w for w in self.weather_zones if w["expires"] > self.tick]

        # Traffic jams
        if random.random() < TRAFFIC_SPAWN_CHANCE:
            jam = {
                "id":      f"J{len(self.traffic_jams)+1}",
                "lat":     self.center_lat + (random.random() - 0.5) * 0.1,
                "lon":     self.center_lon + (random.random() - 0.5) * 0.1,
                "radius":  TRAFFIC_JAM_RADIUS,
                "penalty": random.uniform(TRAFFIC_JAM_MIN_PENALTY, TRAFFIC_JAM_MAX_PENALTY),
                "expires": self.tick + random.randint(TRAFFIC_JAM_MIN_TICKS, TRAFFIC_JAM_MAX_TICKS),
            }
            self.traffic_jams.append(jam)
            self.chaos_log.append(
                f"🚦 Traffic spike at [{jam['lat']:.3f}, {jam['lon']:.3f}] "
                f"— {int((1 - jam['penalty']) * 100)}% slowdown"
            )

        self.traffic_jams = [j for j in self.traffic_jams if j["expires"] > self.tick]

    # ------------------------------------------------------------------
    async def _move_driver(self, idx: int, driver: dict, order: dict) -> float:
        """Move a busy driver one tick along its route. Returns the reward earned."""
        # Check local weather
        local_weather = max(
            (w["type"] for w in self.weather_zones
             if ((driver["lat"] - w["lat"]) ** 2 + (driver["lon"] - w["lon"]) ** 2) ** 0.5 < w["radius"]),
            default=0,
        )

        # Storm may stall the driver entirely
        if local_weather == 2 and random.random() < STORM_STALL_CHANCE:
            self.chaos_log.append(f"⛈️ {driver['name']} stalled by local storm")
            return REWARD_STORM_STALL

        # Compute effective speed
        speed_mult = 1.0
        if local_weather == 1:
            speed_mult *= RAIN_SPEED_MULT
        elif local_weather == 2:
            speed_mult *= STORM_SPEED_MULT

        in_traffic = False
        for jam in self.traffic_jams:
            dist = ((driver["lat"] - jam["lat"]) ** 2 + (driver["lon"] - jam["lon"]) ** 2) ** 0.5
            if dist < jam["radius"]:
                speed_mult *= jam["penalty"]
                in_traffic = True

        nearby_agents = sum(
            1 for j, other in enumerate(self.drivers)
            if j != idx and
            ((driver["lat"] - other["lat"]) ** 2 + (driver["lon"] - other["lon"]) ** 2) ** 0.5 < CONGESTION_RADIUS
        )
        congestion_penalty = 0.0
        if nearby_agents > 0:
            speed_mult *= (0.8 ** nearby_agents)
            congestion_penalty = REWARD_CONGESTION

        actual_speed = BASE_SPEED * speed_mult
        steps = int(actual_speed) if actual_speed >= 1 else (1 if random.random() < actual_speed else 0)

        for _ in range(steps):
            if driver["route"]:
                next_pt = driver["route"].pop(0)
                driver["lon"], driver["lat"] = next_pt[0], next_pt[1]
            else:
                if order["status"] == "assigned":
                    # Driver arrived at pickup
                    order["status"]       = "picked_up"
                    driver["picked_flag"] = 1
                    route_data = await get_route(
                        driver["lat"], driver["lon"],
                        order["dropoff"]["lat"], order["dropoff"]["lon"]
                    )
                    if route_data:
                        driver["route"] = route_data["geometry"]
                        driver["eta"]   = route_data["duration"]
                        if route_data.get("fallback"):
                            self.chaos_log.append(f"⚠️ Fallback route for delivery {order['id']}")
                    emoji = ORDER_TYPE_COLORS.get(order.get("order_type", "parcel"), "📦")
                    self.chaos_log.append(f"🤝 {driver['name']} picked up {emoji} Order {order['id']}")
                    return REWARD_PICKUP

                elif order["status"] == "picked_up":
                    # Driver arrived at dropoff — delivery complete
                    order["status"]       = "delivered"
                    driver["status"]      = "idle"
                    driver["target_id"]   = None
                    driver["picked_flag"] = 0
                    driver["deliveries_done"] = driver.get("deliveries_done", 0) + 1

                    assign_tick = order.get("assign_tick", self.tick)
                    self.delivery_ticks.append(self.tick - assign_tick)

                    emoji = ORDER_TYPE_COLORS.get(order.get("order_type", "parcel"), "📦")
                    self.chaos_log.append(f"🎉 {driver['name']} delivered {emoji} Order {order['id']}!")
                    return REWARD_DELIVERY

        # Ongoing delay penalty while carrying a package
        if driver["picked_flag"] == 1:
            return REWARD_DELAY_PER_TICK + congestion_penalty

        return congestion_penalty

    # ------------------------------------------------------------------
    def _generate_orders(self):
        """Randomly spawn a new order with some probability each tick."""
        if random.random() < ORDER_SPAWN_CHANCE and len(self.orders) < MAX_ORDERS:
            order_type = random.choice(ORDER_TYPES)
            priority   = random.choice(["normal", "normal", "normal", "urgent"])
            new_order  = {
                "id":         f"O{len(self.orders)+1}",
                "order_type": order_type,
                "priority":   priority,
                "pickup": {
                    "lat": self.center_lat + (random.random() - 0.5) * 0.1,
                    "lon": self.center_lon + (random.random() - 0.5) * 0.1,
                },
                "dropoff": {
                    "lat": self.center_lat + (random.random() - 0.5) * 0.1,
                    "lon": self.center_lon + (random.random() - 0.5) * 0.1,
                },
                "status":      "pending",
                "start_time":  time.time(),
                "assign_tick": None,
            }
            emoji = ORDER_TYPE_COLORS.get(order_type, "📦")
            self.chaos_log.append(
                f"📬 New {priority} {emoji} order: {new_order['id']} ({order_type})"
            )
            self.orders.append(new_order)

    # ------------------------------------------------------------------
    def _handle_disruptions(self):
        """
        Randomly disrupt pending or assigned orders.

        Disrupted orders are permanently **cancelled** (not rescheduled).
        If a driver was assigned, they are released back to idle.
        """
        for order in self.orders:
            if order["status"] not in ("pending", "assigned"):
                continue
            if random.random() >= CANCEL_CHANCE:
                continue

            order["status"]     = "cancelled"   # FIX: was incorrectly set to "pending"
            order["assign_tick"] = None
            self.chaos_log.append(f"❌ Order {order['id']} cancelled due to disruption.")

            # Release any assigned driver
            for driver in self.drivers:
                if driver["target_id"] != order["id"]:
                    continue
                old_driver_name = driver["name"]
                driver["status"]     = "idle"
                driver["target_id"]  = None
                driver["route"]      = []
                driver["picked_flag"] = 0

                reschedule_msg = (
                    f"🔁 Order {order['id']} cancelled — {old_driver_name} released & now available"
                )
                self.chaos_log.append(reschedule_msg)
                self.reschedule_events.append({
                    "order_id": order["id"],
                    "driver":   old_driver_name,
                    "tick":     self.tick,
                    "message":  reschedule_msg,
                })
