import aiohttp

OSRM_BASE_URL = "http://router.project-osrm.org"

# Conversion factor: 1 degree of lat/lon ≈ 111 km
DEGREES_TO_METERS = 111_000

# Assumed average speed for straight-line fallback (m/s)
FALLBACK_SPEED_MS = 10.0


async def get_route(start_lat: float, start_lon: float, end_lat: float, end_lon: float) -> dict:
    """
    Async fetch of a driving route between two points via OSRM.

    Returns:
        {
            "geometry": [[lon, lat], ...],
            "distance": float (metres),
            "duration": float (seconds),
            "fallback": bool (True if OSRM was unreachable)
        }
    """
    url = (
        f"{OSRM_BASE_URL}/route/v1/driving/"
        f"{start_lon},{start_lat};{end_lon},{end_lat}"
        f"?overview=full&geometries=geojson&steps=true"
    )
    try:
        timeout = aiohttp.ClientTimeout(total=2)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(url) as response:
                if response.status == 200:
                    data = await response.json()
                    if data.get("code") == "Ok":
                        route = data["routes"][0]
                        return {
                            "geometry": route["geometry"]["coordinates"],  # [[lon, lat], ...]
                            "distance": route["distance"],
                            "duration": route["duration"],
                        }
    except Exception as exc:
        print(f"OSRM Error: {exc}")

    # --- FALLBACK: straight-line approximation ---
    dist_deg = ((start_lat - end_lat) ** 2 + (start_lon - end_lon) ** 2) ** 0.5
    distance_m = dist_deg * DEGREES_TO_METERS
    return {
        "geometry": [[start_lon, start_lat], [end_lon, end_lat]],
        "distance": distance_m,
        "duration": distance_m / FALLBACK_SPEED_MS,
        "fallback": True,
    }
