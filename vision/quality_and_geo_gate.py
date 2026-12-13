import json
import math
import time
import cv2
from pydantic import BaseModel

class GateResult(BaseModel):
    passed: bool
    latency_ms: float
    blur_score: float
    brightness_score: float
    distance_meters: float | None
    rejection_reasons: list[str]

def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Exact great-circle distance between two GPS coordinates in meters."""
    R = 6371000  # Earth radius in meters
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return round(2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a)), 1)

def run_quality_and_geo_gate(
    image_path: str,
    outlet_id: str,
    rep_lat: float,
    rep_lon: float,
    max_geofence_m: float = 150.0,
    min_blur_score: float = 60.0,
) -> GateResult:
    start = time.perf_counter()
    reasons = []

    # 1. Load image & compute OpenCV Quality Metrics
    img = cv2.imread(image_path)
    if img is None:
        return GateResult(
            passed=False, latency_ms=0.0, blur_score=0.0,
            brightness_score=0.0, distance_meters=None,
            rejection_reasons=[f"IMAGE_LOAD_ERROR: Cannot read {image_path}"]
        )

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur_score = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)
    brightness_score = round(float(gray.mean()), 2)

    if blur_score < min_blur_score:
        reasons.append(f"BLURRY_IMAGE (score={blur_score} < {min_blur_score})")
    if brightness_score < 40.0:
        reasons.append(f"TOO_DARK (brightness={brightness_score} < 40)")
    elif brightness_score > 235.0:
        reasons.append(f"OVEREXPOSED_GLARE (brightness={brightness_score} > 235)")

    # 2. Geofence Verification against Registered Outlet Master
    with open("data/sku_catalog.json", "r") as f:
        catalog = json.load(f)

    outlet = catalog["outlets"].get(outlet_id)
    distance_m = None
    if not outlet:
        reasons.append(f"UNKNOWN_OUTLET ({outlet_id} not in master registry)")
    else:
        distance_m = haversine_meters(rep_lat, rep_lon, outlet["lat"], outlet["lon"])
        if distance_m > max_geofence_m:
            reasons.append(f"LOCATION_MISMATCH (rep is {distance_m}m away; max allowed {max_geofence_m}m)")

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return GateResult(
        passed=len(reasons) == 0,
        latency_ms=latency_ms,
        blur_score=blur_score,
        brightness_score=brightness_score,
        distance_meters=distance_m,
        rejection_reasons=reasons,
    )

if __name__ == "__main__":
    # Quick self-test: generate a crisp synthetic test image & test valid vs spoofed GPS
    import numpy as np
    test_img = np.random.randint(80, 180, (480, 640, 3), dtype=np.uint8)
    cv2.imwrite("data/sample_shelves/test_crisp.jpg", test_img)

    print("1. Valid In-Store Capture:")
    print(run_quality_and_geo_gate("data/sample_shelves/test_crisp.jpg", "OUTLET-BLR-001", 12.9718, 77.6413))

    print("\n2. Spoofed Location (Rep 2km away):")
    print(run_quality_and_geo_gate("data/sample_shelves/test_crisp.jpg", "OUTLET-BLR-001", 12.9900, 77.6413))