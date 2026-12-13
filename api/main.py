import os
import shutil
import tempfile
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from vision.quality_and_geo_gate import run_quality_and_geo_gate
from vision.detector import detect_facings
from vision.classifier import classify_retail_asset
from vision.analytics import CommercialAuditReport, compute_commercial_kpis

app = FastAPI(title="Shelf-Vision: AB InBev Retail Execution API", version="1.0.0")

@app.post("/audit-shelf", response_model=CommercialAuditReport)
async def audit_shelf(
    outlet_id: str = Form(...),
    rep_lat: float = Form(...),
    rep_lon: float = Form(...),
    image: UploadFile = File(...),
):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        shutil.copyfileobj(image.file, tmp)
        tmp_path = tmp.name

    try:
        # Gate 1: Quality & GPS Geofence (<50ms)
        gate = run_quality_and_geo_gate(tmp_path, outlet_id, rep_lat, rep_lon)
        if not gate.passed:
            raise HTTPException(status_code=422, detail={"error": "GATE_REJECTED", "reasons": gate.rejection_reasons})

        # Stage 1: Local YOLOv8 Detection
        det = detect_facings(tmp_path, output_path="output/api_stage1.jpg")

        # Stage 2: Adaptive Gemini Vision Classification
        raw_audit, vlm_ms = classify_retail_asset(tmp_path, det.annotated_image_path, det.total_facings_detected)

        # Stage 3: Deterministic Retail Analytics
        return compute_commercial_kpis(outlet_id, gate, raw_audit, det.latency_ms, vlm_ms)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)