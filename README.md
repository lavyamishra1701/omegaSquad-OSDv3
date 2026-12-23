# Ocean Sentinel — AI Satellite Oil Spill Detection & Maritime Attribution System

> **Smart India Hackathon (SIH 2026) — Team Omega Squad (Team ID: 143)**  
> **Maintained Fork:** [https://github.com/lavyamishra1701/omegaSquad-OSDv3](https://github.com/lavyamishra1701/omegaSquad-OSDv3)  
> **Original Team Submission Repo:** [https://github.com/vermajestic/omegaSquad_143](https://github.com/vermajestic/omegaSquad_143)

---

## 1. Project Overview

- **Project Title:** Ocean Sentinel – AI Satellite Oil Spill Detection & Maritime Attribution System
- **Problem Statement ID:** 26143 (National Technical Research Organisation — NTRO)
- **Category & Theme:** Software — Disaster Management & Maritime Surveillance

### The Challenge
1. **Detection Lag:** Vast oceanic Exclusive Economic Zones (EEZs) make manual patrol inspection slow and sparse.
2. **Dynamic Dispersion:** Surface wind drag and ocean currents displace oil slicks continuously, obscuring the release origin.
3. **Forensic Attribution:** Isolating the responsible vessel among dense maritime traffic requires spatio-temporal correlation of AIS trajectories with detected slick geometry.

---

## 2. Key Engineering Features

- **Deep Learning SAR Segmentation & Fallback:** ResNet-34 U-Net inference (`PyTorch` + `SMP`) optimized for single-channel SAR backscatter, paired with an adaptive statistical backscatter screening fallback ($\mu - 0.85\sigma$) and Sentinel-1 10m GSD area calculation ($\text{km}^2$).
- **Spatial Center-of-Mass Geolocation:** Computes true WGS84 spill centroids directly from segmented binary mask pixel distributions rather than static scene centers.
- **4-Pillar AIS Trajectory Attribution Engine:** Groups multi-timestamp AIS pings by vessel, computes Closest Point of Approach (CPA) via Haversine distance, and scores suspects across:
  1. **Spatial Proximity (30%):** Inverse great-circle distance decay within the search corridor.
  2. **Temporal Correlation (25%):** Alignment between vessel CPA timestamp and SAR acquisition window.
  3. **Trajectory & Maneuver Anomaly (25%):** Speed deceleration percentage and course alteration near the slick.
  4. **AIS Continuity & Loitering (20%):** Low-speed discharge behavior detection (`< 10 knots`).
- **Interactive Maritime GIS Dashboard:** React 19 + TypeScript + Leaflet command center with dynamic RGBA mask overlays, vessel track polylines, and incident analytics.

---

## 3. System Architecture

For mathematical formulations and extended system design, see [docs/architecture.md](docs/architecture.md).

```text
+-----------------------------------------------------------------------------+
|                                Frontend                                     |
|           React 19 + TypeScript + Vite + Tailwind CSS + Lucide Icons        |
|  - Real-time Leaflet Map (Esri Satellite / Dark / Nautical Basemaps)        |
|  - Dynamic Base64 RGBA Mask Overlay with Opacity Controls                   |
|  - Suspect Vessel Matrix & 4-Pillar Attribution Breakdown                   |
|  - SAR Scene Upload & Live Detection Studio                                 |
+-------------------------------------+---------------------------------------+
                                      | HTTP REST / JSON
                                      v
+-----------------------------------------------------------------------------+
|                             Backend API Gateway                             |
|                           FastAPI + Uvicorn (Python 3.10+)                  |
|  - POST /api/v1/detection/upload       : SAR Segmentation & Centroid Calc   |
|  - GET  /api/v1/attribution/candidates : Haversine CPA & 4-Pillar Scoring   |
|  - GET  /api/v1/status                 : Model & Inference Health Status    |
|  - GET  /healthz                       : Production Liveness Probe          |
+---------------------+-------------------------------+-----------------------+
                      |                               |
                      v                               v
+-----------------------------+     +-----------------------------------------+
|     AI / CV Pipeline        |     |     AIS Trajectory Attribution Engine   |
|  ResNet-34 U-Net (PyTorch)  |     |  - Multi-Ping Track Grouping            |
|  - 1-ch SAR Backscatter     |     |  - Haversine CPA Distance (km)          |
|  - Adaptive SAR Fallback    |     |  - Deceleration & Heading Shift         |
|  - WGS84 Mask Centroid      |     |  - 4-Pillar Weighted Suspect Ranking    |
+-----------------------------+     +-----------------------------------------+
```

---

## 4. Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 19, TypeScript, Vite, Tailwind CSS, Lucide Icons, Recharts |
| **GIS Mapping** | Leaflet, React-Leaflet, Esri ArcGIS World Imagery |
| **Backend API** | FastAPI, Uvicorn, Python 3.10+ |
| **ML & Geometry** | PyTorch, Segmentation Models PyTorch (SMP), ResNet-34 U-Net, NumPy, Pillow |

---

## 5. Setup & Local Execution

### Prerequisites
- **Node.js** (v18+) & **npm**
- **Python** (v3.10+) & **pip**

### Step 1: Clone & Configure Environment
```bash
git clone https://github.com/lavyamishra1701/omegaSquad-OSDv3.git
cd omegaSquad-OSDv3
cp .env.example .env
```

### Step 2: Install Dependencies
```bash
# Frontend
npm install

# Backend
pip install -r backend/requirements.txt
```

### Step 3: Run Both Servers

#### Terminal 1 — FastAPI Backend:
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```
API docs available at **`[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)`**.

#### Terminal 2 — React Frontend:
```bash
npm run dev
```
Application available at **`http://localhost:5173`**. *(Windows users can also run `start.bat`.)*

---

## 6. Screenshots

### Dashboard & Live Monitoring
![Dashboard Overview](assets/screenshots/01_dashboard.png)
![Live Maritime Monitoring](assets/screenshots/03_live_monitoring.png)

### SAR Spill Segmentation & Forensic Attribution
![SAR Spill Detection](assets/screenshots/04_spill_detection.png)
![Analytics](assets/screenshots/06_analytics.png)

---

## 7. Demo & Presentation

- **Video Walkthrough:** [Watch on YouTube](https://youtu.be/TVkDQeyfqsU) ([Timestamps](submission/DEMO.md))
- **Presentation Deck:** [View Slides on Google Drive](https://drive.google.com/file/d/1dDokWenjOo_9_UtP0QbXfINCol6P7-w7/view?usp=sharing) ([Outline](submission/PRESENTATION.md))

---

## 8. Team & Contributions

Built by **Team Omega Squad (ID: 143)** for **Smart India Hackathon (SIH 2026)** (Team Lead: Raunak Rana / [`vermajestic`](https://github.com/vermajestic)).

### My Contributions — Lavya Mishra ([`lavyamishra1701`](https://github.com/lavyamishra1701))
- Architected the FastAPI REST integration layer (`/api/v1/detection/upload`, `/api/v1/attribution/candidates`) and threadpool-isolated inference pipeline.
- Implemented multi-timestamp AIS trajectory grouping, Haversine Closest Point of Approach (CPA) calculation, and the 4-pillar behavioral attribution scoring engine.
- Integrated TypeScript frontend API services (`detectionService.ts`, `attributionService.ts`) with live backend inference and fallback handling.
