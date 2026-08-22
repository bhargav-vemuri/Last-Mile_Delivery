# 🚚 Last-Mile Delivery — Multi-Agent RL Simulation

A real-time, full-stack simulation of last-mile delivery operations powered by **Deep Q-Learning (DQN)** and **OSRM** routing. Drivers navigate a live map under dynamic weather, traffic jams, and order disruptions — all dispatched by a self-learning RL agent.

> **Live Demo** → *[Deploy to Vercel & Render — see below](#-deployment)*

---

## ✨ Features

| Feature | Details |
|---|---|
| **RL Dispatcher** | Custom NumPy MLP Q-network with experience replay & ε-decay assigns orders to drivers |
| **Real Routing** | OSRM API provides turn-by-turn road geometry; graceful straight-line fallback if offline |
| **Chaos Engine** | Dynamic weather zones (rain/storm) and traffic jams spawn/expire each tick |
| **Live Map** | Leaflet map centered on Hyderabad shows drivers, routes, weather & traffic overlays |
| **Analytics Modal** | Post-simulation charts: AI vs baseline delivery rate, reward curve, driver performance |
| **Speed Control** | Adjustable simulation speed (1×–10×) with a safe polling cap |
| **Toast Notifications** | Real-time driver rescheduling alerts pushed from backend events |

---

## 🛠️ Tech Stack

### Backend
| | |
|---|---|
| **Framework** | [FastAPI](https://fastapi.tiangolo.com/) + Uvicorn (async Python) |
| **RL Agent** | Custom DQN — hand-coded MLP with NumPy (no PyTorch/TF dependency) |
| **Routing** | [OSRM](http://project-osrm.org/) public API via `aiohttp` (non-blocking) |
| **Concurrency** | `asyncio.Lock` protects shared simulation state from race conditions |
| **Logging** | `RotatingFileHandler` — max 5 MB, 2 backups |

### Frontend
| | |
|---|---|
| **Framework** | [Vite](https://vitejs.dev/) + [React 19](https://react.dev/) |
| **Map** | [Leaflet](https://leafletjs.com/) via `react-leaflet` |
| **Charts** | [Chart.js](https://www.chartjs.org/) via `react-chartjs-2` |
| **HTTP** | [Axios](https://axios-http.com/) |
| **Styling** | Vanilla CSS with CSS custom properties (no CSS framework) |

---

## 🧠 Reinforcement Learning

The agent uses a **centralized DQN** to select the best available driver for each pending order.

### State Space (6D per driver-order pair)
| Index | Feature | Description |
|---|---|---|
| 0 | Lat offset | Normalised driver → target latitude delta |
| 1 | Lon offset | Normalised driver → target longitude delta |
| 2 | Traffic penalty | Max jam penalty at driver's location (0–1) |
| 3 | Weather severity | 0 = Clear · 1 = Rain · 2 = Storm |
| 4 | Congestion | Nearby driver density, capped at 1 |
| 5 | Picked flag | 0 = heading to pickup · 1 = heading to dropoff |

### Reward Function
| Event | Reward |
|---|---|
| Pickup reached | **+15** |
| Delivery completed | **+50** |
| Each tick carrying a package | −0.2 |
| Congestion delay | −2 |
| Storm stall | −3 |
| Route fetch failure | −10 |

### Training
- **Architecture**: Input(6) → ReLU(24) → ReLU(16) → Q-values(n_drivers)
- **Experience Replay**: `deque(maxlen=200)`, batch size 8
- **Epsilon decay**: ε starts at 1.0, decays ×0.995 per step → floor 0.05
- **Discount factor**: γ = 0.95 · **Learning rate**: α = 0.01

---

## 📁 Project Structure

```
Last_mile_Delivery/
├── backend/
│   ├── main.py            # FastAPI app, simulation loop, REST endpoints
│   ├── agent.py           # DQN agent (NumPy MLP, ε-greedy, experience replay)
│   ├── env.py             # Simulation environment (async step, chaos engine)
│   ├── services/
│   │   ├── __init__.py
│   │   └── osrm.py        # Async OSRM routing + straight-line fallback
│   ├── requirements.txt
│   ├── Procfile           # Render.com start command
│   └── .env.example       # Environment variable template
├── frontend/
│   ├── src/
│   │   ├── App.jsx        # Main dashboard, state, polling, analytics modal
│   │   ├── App.css        # Design system (CSS variables, dark theme)
│   │   ├── main.jsx
│   │   └── components/
│   │       └── MapComponent.jsx   # Leaflet map with icon caching
│   ├── index.html
│   ├── vite.config.js
│   ├── vercel.json        # Vercel SPA routing config
│   └── .env.example       # VITE_API_BASE template
├── render.yaml            # Render Blueprint (one-click backend deploy)
└── .gitignore
```

---

## 🚀 Local Setup

### Prerequisites
- Python **3.10+**
- Node.js **18+**

### 1 — Backend

```bash
cd backend

# Create & activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# Install dependencies
pip install -r requirements.txt

# (Optional) copy env template
cp .env.example .env

# Start server
python main.py
# → API running at http://localhost:8000
# → Docs at      http://localhost:8000/docs
```

### 2 — Frontend

```bash
cd frontend

# Install dependencies
npm install

# Copy env template and set backend URL
cp .env.example .env
# Edit .env: VITE_API_BASE=http://localhost:8000

# Start dev server
npm run dev
# → Dashboard at http://localhost:5173
```

---

## ☁️ Deployment

### Backend → [Render](https://render.com) (Free tier)

1. Push this repo to GitHub.
2. Go to **Render Dashboard → New → Blueprint** and connect your repo — `render.yaml` handles everything automatically.
3. Set the **`ALLOWED_ORIGINS`** environment variable to your Vercel frontend URL (e.g. `https://your-app.vercel.app`).

> ⚠️ Render free tier **spins down after 15 min of inactivity** — the first request after sleep takes ~30 s. Upgrade to Starter ($7/mo) to avoid cold starts.

### Frontend → [Vercel](https://vercel.com) (Free tier)

1. Import your GitHub repo in the **Vercel Dashboard**.
2. Set **Framework Preset** to `Vite`.
3. Add environment variable:
   - `VITE_API_BASE` = `https://your-render-service.onrender.com`
4. Deploy. `vercel.json` handles SPA routing automatically.

---

## 🗺️ API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/status` | Simulation state, weather, stats, chaos log |
| `GET` | `/drivers` | All driver positions and statuses |
| `GET` | `/orders` | All orders and their statuses |
| `GET` | `/analytics` | Full post-run analytics (charts data) |
| `POST` | `/simulation/start?n_drivers=N` | Start simulation with N drivers (5–30) |
| `POST` | `/simulation/stop` | Stop simulation |
| `POST` | `/simulation/reset` | Reset environment and agent stats |
| `POST` | `/simulation/speed?speed=X` | Set speed multiplier (0.1–20) |

Interactive docs available at **`/docs`** (Swagger UI) when running locally.

---

## 🗺️ Map Legend

| Symbol | Meaning |
|---|---|
| 🔵 Purple circle | Idle driver |
| 🔵 Cyan glowing circle | Busy driver (en route) |
| 🟡 Yellow square | Pending order (pickup) |
| 🟣 Purple square | Assigned order |
| 🟢 Green square | Picked-up order |
| ⬜ Faded square | Dropoff location |
| 🔴 Red circle | Traffic jam |
| 🔵 Blue circle | Rain zone |
| ⬛ Grey circle | Storm zone |
| --- Dashed line | Active driver route |

---

## 📄 License

MIT — free to use, modify, and distribute.
