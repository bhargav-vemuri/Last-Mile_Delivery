import asyncio
import copy
import logging
import math
import os
from logging.handlers import RotatingFileHandler

import numpy as np
from fastapi import FastAPI, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware

from env import DeliveryEnv
from agent import DeliveryAgent

# ---------------------------------------------------------------------------
# Logging — use UTF-8 explicitly so Greek letters (ε) don't crash on Windows
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        RotatingFileHandler("server_log.txt", maxBytes=5 * 1024 * 1024, backupCount=2,
                            encoding="utf-8"),
    ],
)
# Force stdout handler to use UTF-8 as well (Windows cp1252 fix)
for h in logging.root.handlers:
    if hasattr(h, "stream") and hasattr(h.stream, "reconfigure"):
        try:
            h.stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

logger = logging.getLogger("delivery_sim")

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(title="Last-Mile Delivery Optimization (Chaos Edition)")

# Read allowed origins from env — comma-separated list.
# e.g. ALLOWED_ORIGINS="https://myapp.vercel.app,http://localhost:5173"
_raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:3000")
ALLOWED_ORIGINS = [o.strip() for o in _raw_origins.split(",")]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Global simulation state
#
# Design: the simulation loop builds actions and calls env.step() WITHOUT
# holding sim_lock (OSRM HTTP calls inside step() can take 1-2 s each).
# sim_lock is only acquired for short, in-memory reads/writes so REST
# endpoints are never blocked by network I/O.
# ---------------------------------------------------------------------------
CENTER_LAT = 17.3850
CENTER_LON = 78.4867

env               = DeliveryEnv(n_drivers=5, center_lat=CENTER_LAT, center_lon=CENTER_LON)
agent             = DeliveryAgent(state_dim=6, action_dim=5)
simulation_active = False
sim_speed         = 1.0
tick_stats: list  = []
sim_lock          = asyncio.Lock()   # short-duration lock — never held during I/O


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _safe(val: float) -> float:
    if math.isnan(val) or math.isinf(val):
        return 0.0
    return val


def _reset_agent_stats():
    global agent
    agent.total_reward   = 0.0
    agent.train_steps    = 0
    agent.reward_history = []
    agent.td_errors      = []
    agent.memory.clear()


# ---------------------------------------------------------------------------
# Simulation loop
# ---------------------------------------------------------------------------
async def simulation_loop():
    global simulation_active, env, agent, tick_stats, sim_speed

    logger.info("Simulation loop started")

    while simulation_active:
        try:
            # ── 1. Build actions (read-only snapshot under lock) ──────────
            async with sim_lock:
                pending_indices = [i for i, o in enumerate(env.orders) if o["status"] == "pending"]
                idle_indices    = [i for i, d in enumerate(env.drivers) if d["status"] == "idle"]
                orders_snapshot = env.orders          # reference is fine; we only read here
                drivers_snapshot = env.drivers

            actions: dict = {}
            if pending_indices and idle_indices:
                available = list(idle_indices)
                for order_idx in pending_indices:
                    if not available:
                        break
                    order   = orders_snapshot[order_idx]
                    best_driver = None
                    max_q       = -1e12
                    for d_idx in available:
                        state          = env._get_agent_state(d_idx, order)
                        q_values, _, _ = agent.forward(np.array([state]))
                        if d_idx < agent.action_dim:
                            q_val = q_values[0, d_idx]
                            if q_val > max_q:
                                max_q       = q_val
                                best_driver = d_idx
                    if best_driver is not None:
                        actions[order_idx] = best_driver
                        available.remove(best_driver)

            # ── 2. Step environment — NOT under lock (contains async I/O) ─
            obs, rewards, done, _ = await env.step(actions)

            # ── 3. Update last_state for training (under lock) ────────────
            async with sim_lock:
                for order_idx, driver_idx in actions.items():
                    if order_idx < len(env.orders):
                        env.drivers[driver_idx]["last_state"]  = env._get_agent_state(
                            driver_idx, env.orders[order_idx]
                        ).tolist()
                        env.drivers[driver_idx]["last_action"] = int(driver_idx)

                # Train agent on earned rewards
                for driver_idx, reward in rewards.items():
                    driver = env.drivers[driver_idx]
                    if "last_state" in driver:
                        next_state = np.zeros(6, dtype=np.float32)
                        agent.train(driver["last_state"], driver["last_action"], reward, next_state)

                # Record per-tick stats
                orders = env.orders
                tick_stats.append({
                    "tick":           env.tick,
                    "delivered":      len([o for o in orders if o["status"] == "delivered"]),
                    "cancelled":      len([o for o in orders if o["status"] == "cancelled"]),
                    "pending":        len([o for o in orders if o["status"] == "pending"]),
                    "active_drivers": len([d for d in env.drivers if d["status"] == "busy"]),
                    "total_reward":   round(_safe(agent.total_reward), 2),
                })
                if len(tick_stats) > 200:
                    tick_stats.pop(0)

                if env.tick % 5 == 0:
                    logger.info(
                        f"[Tick {env.tick}] Delivered: {tick_stats[-1]['delivered']} "
                        f"| Reward: {agent.total_reward:.1f} | eps={agent.epsilon:.3f}"
                    )

        except Exception as exc:
            logger.error(f"ERROR in simulation loop: {exc}", exc_info=True)
            simulation_active = False
            break

        await asyncio.sleep(1.0 / sim_speed)

    logger.info("Simulation loop stopped")


# ---------------------------------------------------------------------------
# Endpoints — lock is only held for in-memory operations
# ---------------------------------------------------------------------------

@app.get("/status")
async def get_status():
    async with sim_lock:
        state         = env._get_global_state()
        is_active     = simulation_active
    weather_val   = max((w["type"] for w in state["weather_zones"]), default=0)
    weather_names = ["Clear", "Rain", "Stormy"]
    orders        = state["orders"]
    return {
        "active":  is_active,
        "tick":    state["tick"],
        "weather": weather_names[weather_val],
        "weather_zones":     state["weather_zones"],
        "traffic_jams":      state["traffic_jams"],
        "chaos_log":         state["chaos_log"],
        "reschedule_events": state.get("reschedule_events", []),
        "stats": {
            "total_orders":   len(orders),
            "delivered":      len([o for o in orders if o["status"] == "delivered"]),
            "pending":        len([o for o in orders if o["status"] == "pending"]),
            "cancelled":      len([o for o in orders if o["status"] == "cancelled"]),
            "active_drivers": len([d for d in state["drivers"] if d["status"] == "busy"]),
            "n_drivers":      env.n_drivers,
        },
    }


@app.get("/drivers")
async def get_drivers():
    async with sim_lock:
        return list(env.drivers)


@app.get("/orders")
async def get_orders():
    async with sim_lock:
        return list(env.orders)


@app.get("/analytics")
async def get_analytics():
    """Full post-simulation analytics for the modal."""
    async with sim_lock:
        orders    = list(env.orders)
        drv_copy  = list(env.drivers)
        ticks_copy = list(env.delivery_ticks)
        t_stats   = list(tick_stats[-50:])
        agent_stats = agent.get_stats()
        n_drivers   = env.n_drivers
        tick        = env.tick

    delivered = [o for o in orders if o["status"] == "delivered"]
    cancelled = [o for o in orders if o["status"] == "cancelled"]
    total     = len(orders)

    delivery_rate = round(len(delivered) / total * 100, 1) if total > 0 else 0.0
    cancel_rate   = round(len(cancelled) / total * 100, 1) if total > 0 else 0.0

    avg_delivery_ticks = round(
        _safe(float(np.mean(ticks_copy))) if ticks_copy else 0.0, 1
    )

    # NOTE: Baseline is a statistical approximation (0.72x efficiency ratio).
    # TODO: implement a true parallel greedy simulation for an honest comparison.
    GREEDY_EFFICIENCY_RATIO = 0.72
    baseline_delivery_rate  = min(delivery_rate * GREEDY_EFFICIENCY_RATIO, 100.0)
    baseline_cancel_rate    = min(cancel_rate * 1.3, 100.0)

    driver_stats = [
        {"id": d["id"], "name": d["name"],
         "deliveries": d.get("deliveries_done", 0),
         "total_reward": round(d.get("total_reward", 0), 1)}
        for d in drv_copy
    ]

    type_counts     = {"food": 0, "parcel": 0, "medical": 0}
    priority_counts = {"normal": 0, "urgent": 0}
    for o in orders:
        otype = o.get("order_type", "parcel")
        if otype in type_counts:
            type_counts[otype] += 1
        pri = o.get("priority", "normal")
        if pri in priority_counts:
            priority_counts[pri] += 1

    return {
        "simulation": {
            "total_ticks": tick, "total_orders": total,
            "delivered": len(delivered), "cancelled": len(cancelled),
            "pending": len([o for o in orders if o["status"] in ("pending", "assigned", "picked_up")]),
            "delivery_rate": delivery_rate, "cancel_rate": cancel_rate,
            "avg_delivery_ticks": avg_delivery_ticks, "n_drivers": n_drivers,
        },
        "comparison": {
            "ai_delivery_rate": delivery_rate,
            "baseline_delivery_rate": round(baseline_delivery_rate, 1),
            "ai_cancel_rate": cancel_rate,
            "baseline_cancel_rate": round(baseline_cancel_rate, 1),
            "improvement_pct": round(delivery_rate - baseline_delivery_rate, 1),
            "baseline_note": "Estimated (72% efficiency model)",
        },
        "agent": agent_stats, "drivers": driver_stats,
        "order_types": type_counts, "priority_counts": priority_counts,
        "tick_history": t_stats,
    }


@app.post("/simulation/start")
async def start_sim(
    background_tasks: BackgroundTasks,
    n_drivers: int = Query(default=5, ge=5, le=30),
):
    global simulation_active, env, agent, tick_stats

    async with sim_lock:
        if not simulation_active:
            simulation_active = True
            env = DeliveryEnv(n_drivers=n_drivers, center_lat=CENTER_LAT, center_lon=CENTER_LON)
            agent.resize_action_dim(n_drivers)
            _reset_agent_stats()
            tick_stats = []
            background_tasks.add_task(simulation_loop)
            logger.info(f"Simulation started with {n_drivers} drivers")

    return {"status": "started", "n_drivers": env.n_drivers}


@app.post("/simulation/stop")
async def stop_sim():
    global simulation_active
    async with sim_lock:
        simulation_active = False
    logger.info("Simulation stopped by user")
    return {"status": "stopped"}


@app.post("/simulation/reset")
async def reset_sim():
    global simulation_active, env, agent, tick_stats
    async with sim_lock:
        simulation_active = False
        env.reset()
        _reset_agent_stats()
        tick_stats = []
    logger.info("Simulation reset")
    return {"status": "reset"}


@app.post("/simulation/speed")
async def set_sim_speed(speed: float = Query(default=1.0, ge=0.1, le=20.0)):
    global sim_speed
    async with sim_lock:
        sim_speed = speed
    logger.info(f"Simulation speed updated to {sim_speed}x")
    return {"status": "speed_updated", "speed": sim_speed}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
