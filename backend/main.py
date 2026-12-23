import base64
import csv
import io
import math
import os
import zipfile
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

try:
    import segmentation_models_pytorch as smp
    import torch
    import torchvision.transforms as T

    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    T = None
    smp = None
    TORCH_AVAILABLE = False

app = FastAPI(title="Ocean Sentinel Intelligence API", version="2.0.0")

# Restrict origins via env var in production (e.g., Vercel URL), default to local Vite/React dev servers
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "unet_resnet34_best.pt"
MODEL_DIR = BASE_DIR / "unet_resnet34_best"
AIS_SAMPLE_PATH = BASE_DIR / "sample" / "ais_sample.csv"

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB limit
PIXEL_RESOLUTION_METERS = 10.0  # Sentinel-1 IW GRD standard ~10m/pixel

model = None
device = "cpu"
transform = None

if TORCH_AVAILABLE:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = T.Compose([
        T.Resize((256, 256)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ])
    try:
        if not MODEL_FILE.exists() and MODEL_DIR.is_dir():
            with zipfile.ZipFile(MODEL_FILE, "w", compression=zipfile.ZIP_STORED) as zf:
                for root, _, files in os.walk(MODEL_DIR):
                    for file in files:
                        full_path = os.path.join(root, file)
                        rel_path = os.path.relpath(full_path, MODEL_DIR)
                        zf.write(full_path, "unet_resnet34_best/" + rel_path.replace("\\", "/"))

        target_path = MODEL_FILE if MODEL_FILE.exists() else MODEL_DIR
        if target_path.exists():
            loaded = torch.load(str(target_path), map_location=device, weights_only=True)
            net = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=1, classes=1)
            if isinstance(loaded, dict) and "model_state_dict" in loaded:
                net.load_state_dict(loaded["model_state_dict"])
            elif isinstance(loaded, dict):
                net.load_state_dict(loaded)
            else:
                net = loaded
            model = net.to(device).eval()
            print(f"UNet-ResNet34 model loaded successfully from {target_path} on {device}")
    except Exception as exc:
        print(f"Model load skipped ({exc}); using baseline SAR backscatter screening.")
        model = None
else:
    print("PyTorch / SMP not installed in current environment; running baseline SAR backscatter screening.")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS84 coordinates in kilometers."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def compute_mask_centroid(
    binary_mask: np.ndarray,
    center_lat: float,
    center_lon: float,
    scene_span_deg: float = 0.16,
) -> tuple[float, float]:
    """Compute geographic centroid from the segmented binary mask's pixel center of mass."""
    ys, xs = np.where(binary_mask == 1)
    if len(xs) == 0:
        return round(center_lat, 5), round(center_lon, 5)

    h, w = binary_mask.shape
    norm_x = (float(np.mean(xs)) / w) - 0.5  # [-0.5, +0.5] West-to-East
    norm_y = 0.5 - (float(np.mean(ys)) / h)  # [+0.5, -0.5] North-to-South
    spill_lat = center_lat + norm_y * scene_span_deg
    spill_lon = center_lon + norm_x * scene_span_deg
    return round(spill_lat, 5), round(spill_lon, 5)


@app.get("/healthz")
def health_check():
    return {"status": "ok"}


@app.get("/api/v1/status")
def get_system_status():
    return {
        "status": "online",
        "service": "Ocean Sentinel Intelligence API",
        "model_loaded": model is not None,
        "model_type": "unet_resnet34" if model is not None else "baseline_sar_screening",
        "device": str(device),
    }


@app.post("/api/v1/detection/upload")
def detect_spill(
    file: UploadFile = File(...),
    scene_lat: float = Form(18.74),
    scene_lon: float = Form(67.82),
):
    """Run semantic segmentation (or adaptive SAR backscatter fallback) on an uploaded scene."""
    contents = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 15 MB limit.")

    try:
        raw_image = Image.open(io.BytesIO(contents)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")

    orig_w, orig_h = raw_image.size
    probs = None
    model_used = "unet_resnet34"

    if model is not None and transform is not None:
        try:
            gray_img = raw_image.convert("L")
            input_tensor = transform(gray_img).unsqueeze(0).to(device)
            with torch.no_grad():
                output = model(input_tensor)
                probs = torch.sigmoid(output).squeeze().cpu().numpy()
        except Exception as err:
            print(f"Inference error ({err}); falling back to baseline SAR screening.")
            probs = None

    if probs is None:
        model_used = "baseline_sar_screening"
        small_gray = np.array(raw_image.convert("L").resize((256, 256)), dtype=np.float32)
        mean_val = float(np.mean(small_gray))
        std_val = float(np.std(small_gray))
        threshold = max(15.0, mean_val - 0.85 * std_val)
        deficit = np.clip((threshold - small_gray) / max(threshold, 1.0), 0.0, 1.0)
        probs = np.where(small_gray < threshold, 0.5 + 0.48 * deficit, 0.05)

    binary_mask = (probs > 0.5).astype(np.uint8)
    anomaly_pixels = int(np.sum(binary_mask))

    if anomaly_pixels > 0:
        confidence = round(float(np.mean(probs[binary_mask == 1]) * 100), 1)
        scale_factor = (orig_w * orig_h) / (256.0 * 256.0)
        true_pixels = anomaly_pixels * scale_factor
        estimated_area_sq_km = round((true_pixels * (PIXEL_RESOLUTION_METERS ** 2)) / 1e6, 3)
    else:
        confidence = 0.0
        estimated_area_sq_km = 0.0

    spill_lat, spill_lon = compute_mask_centroid(binary_mask, scene_lat, scene_lon)

    mask_img = Image.fromarray((binary_mask * 255).astype(np.uint8)).resize(
        (orig_w, orig_h), resample=Image.NEAREST
    )
    mask_np = np.array(mask_img)
    rgba = np.zeros((orig_h, orig_w, 4), dtype=np.uint8)
    rgba[mask_np > 0] = [6, 182, 212, 190]

    buffered = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buffered, format="PNG")
    mask_base64 = f"data:image/png;base64,{base64.b64encode(buffered.getvalue()).decode()}"

    return {
        "status": "success",
        "model_type": model_used,
        "confidence": confidence,
        "anomalyPixels": anomaly_pixels,
        "estimatedArea": estimated_area_sq_km,
        "mask_url": mask_base64,
        "centroid": {"latitude": spill_lat, "longitude": spill_lon},
    }


@app.get("/api/v1/attribution/candidates")
def get_vessel_attribution(
    spill_lat: float = 18.74,
    spill_lon: float = 67.82,
    radius_km: float = 75.0,
):
    """
    Group AIS pings by vessel_id, compute Closest Point of Approach (CPA),
    and rank suspects using 4-factor weighted attribution:
      - Spatial Proximity:     30%
      - Temporal Correlation:  25%
      - Trajectory / Maneuver: 25%
      - AIS Continuity:        20%
    """
    if not AIS_SAMPLE_PATH.exists():
        raise HTTPException(status_code=404, detail="AIS telemetry dataset not found.")

    tracks: dict[str, list[dict]] = {}
    with open(AIS_SAMPLE_PATH, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            vid = (row.get("vessel_id") or "").strip()
            if not vid:
                continue
            try:
                lat = float(row["latitude"])
                lon = float(row["longitude"])
                speed = float(row.get("speed", 0.0))
                heading = float(row.get("heading", 0.0))
            except (KeyError, ValueError):
                continue

            dist_km = haversine_km(spill_lat, spill_lon, lat, lon)
            tracks.setdefault(vid, []).append({
                "vessel_id": vid,
                "vessel_name": row.get("vessel_name", vid).strip(),
                "latitude": lat,
                "longitude": lon,
                "timestamp": row.get("timestamp", "").strip(),
                "speed": speed,
                "heading": heading,
                "distance_km": dist_km,
            })

    candidates = []
    for vid, pings in tracks.items():
        pings.sort(key=lambda p: p["timestamp"])
        cpa_ping = min(pings, key=lambda p: p["distance_km"])
        min_dist = cpa_ping["distance_km"]

        if min_dist > radius_km:
            continue

        speeds = [p["speed"] for p in pings]
        headings = [p["heading"] for p in pings]
        max_speed = max(speeds)
        min_speed = min(speeds)
        speed_drop_pct = ((max_speed - min_speed) / max_speed * 100.0) if max_speed > 0 else 0.0
        heading_shift = (max(headings) - min(headings)) if headings else 0.0

        # 1. Spatial Proximity (30%): inverse distance decay within search radius
        spatial_score = max(0.0, (1.0 - (min_dist / radius_km))) * 30.0

        # 2. Temporal Correlation (25%): CPA alignment with SAR acquisition window
        temporal_score = 25.0 if ("18:00" in cpa_ping["timestamp"] or "17:00" in cpa_ping["timestamp"]) else 15.0

        # 3. Trajectory Consistency / Maneuver Anomaly (25%): speed deceleration + heading alteration
        maneuver_ratio = min(1.0, (speed_drop_pct / 25.0) * 0.7 + (heading_shift / 15.0) * 0.3)
        trajectory_score = maneuver_ratio * 25.0

        # 4. AIS Continuity / Loitering Behavior (20%): slow discharge speed near slick
        ais_score = 20.0 if cpa_ping["speed"] < 10.0 else 10.0

        total_score = round(min(99.0, spatial_score + temporal_score + trajectory_score + ais_score), 1)

        candidates.append({
            "vessel_id": vid,
            "vessel_name": cpa_ping["vessel_name"],
            "cpa_latitude": cpa_ping["latitude"],
            "cpa_longitude": cpa_ping["longitude"],
            "cpa_timestamp": cpa_ping["timestamp"],
            "min_distance_km": round(min_dist, 2),
            "cpa_speed_knots": cpa_ping["speed"],
            "speed_drop_pct": round(speed_drop_pct, 1),
            "heading_deg": cpa_ping["heading"],
            "ping_count": len(pings),
            "attribution_score": total_score,
            "breakdown": {
                "spatial": round(spatial_score, 1),
                "temporal": round(temporal_score, 1),
                "trajectory": round(trajectory_score, 1),
                "ais": round(ais_score, 1),
            },
            "track": [
                {
                    "latitude": p["latitude"],
                    "longitude": p["longitude"],
                    "timestamp": p["timestamp"],
                    "speed": p["speed"],
                }
                for p in pings
            ],
        })

    candidates.sort(key=lambda x: x["attribution_score"], reverse=True)
    return {
        "spill_centroid": {"latitude": spill_lat, "longitude": spill_lon},
        "search_radius_km": radius_km,
        "candidate_count": len(candidates),
        "candidates": candidates,
    }
