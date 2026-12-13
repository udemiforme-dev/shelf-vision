import glob
import json
import os
import sys
import cv2
import numpy as np

# Ensure root project imports work
sys.path.append(os.path.abspath("."))

from vision.quality_and_geo_gate import run_quality_and_geo_gate
from vision.detector import detect_facings
from vision.classifier import classify_retail_asset
from vision.analytics import compute_commercial_kpis

def run_negative_guardrail_tests() -> tuple[int, int]:
    """Tests that Gate 1 blocks spoofed GPS and blurry images in <50ms."""
    passed = 0
    total = 2

    # 1. Blurry image test (uniform gray image -> blur score ~0)
    blurry_path = "output/test_blurry.jpg"
    os.makedirs("output", exist_ok=True)
    cv2.imwrite(blurry_path, np.full((480, 640, 3), 128, dtype=np.uint8))
    g1 = run_quality_and_geo_gate(blurry_path, "OUTLET-BLR-001", 12.9718, 77.6413)
    if not g1.passed and any("BLURRY_IMAGE" in r for r in g1.rejection_reasons):
        passed += 1
        print(f"  [PASS] Negative Test 1: Blurry Image Rejected ({g1.latency_ms}ms)")
    else:
        print(f"  [FAIL] Negative Test 1: Blurry Image was not rejected")

    # 2. Spoofed GPS test (Rep 2km away)
    crisp_imgs = [p for p in sorted(glob.glob("data/sample_shelves/*")) if "test_crisp" not in p]
    if crisp_imgs:
        g2 = run_quality_and_geo_gate(crisp_imgs[0], "OUTLET-BLR-001", 12.9900, 77.6413)
        if not g2.passed and any("LOCATION_MISMATCH" in r for r in g2.rejection_reasons):
            passed += 1
            print(f"  [PASS] Negative Test 2: Spoofed GPS (2km) Rejected ({g2.latency_ms}ms)")
        else:
            print(f"  [FAIL] Negative Test 2: Spoofed GPS was not rejected")

    return passed, total

def run_benchmark():
    images = [p for p in sorted(glob.glob("data/sample_shelves/*")) if "test_crisp" not in p]
    if not images:
        print("No sample shelf images found in data/sample_shelves/")
        return

    print("\n" + "=" * 95)
    print("  SHELF-VISION (AB InBev): AUTOMATED RETAIL EXECUTION BENCHMARK")
    print("=" * 95)

    print("\n[PHASE 1] Running Pre-Inference Security & Quality Guardrails...")
    neg_pass, neg_total = run_negative_guardrail_tests()

    print(f"\n[PHASE 2] Auditing {len(images)} Real Retail Store Photos (Shelves, Coolers, Displays)...")
    reports = []

    for idx, img_path in enumerate(images, start=1):
        fname = os.path.basename(img_path)[:12]
        gate = run_quality_and_geo_gate(img_path, "OUTLET-BLR-001", 12.9718, 77.6413)
        if not gate.passed:
            print(f"  [{idx:02d}] {fname}... | GATE REJECTED: {gate.rejection_reasons}")
            continue

        det = detect_facings(img_path, output_path=f"output/eval_stage1_{idx:02d}.jpg")
        raw_audit, vlm_ms = classify_retail_asset(img_path, det.annotated_image_path, det.total_facings_detected)
        report = compute_commercial_kpis("OUTLET-BLR-001", gate, raw_audit, det.latency_ms, vlm_ms)
        reports.append({"file": os.path.basename(img_path), **report.model_dump()})

        purity_str = f"{report.cooler_purity_pct}%" if report.cooler_purity_pct is not None else "N/A"
        print(
            f"  [{idx:02d}] {fname}... | {report.asset_type:<15} | "
            f"ABI:{report.abi_beer_units:<3} Comp:{report.competitor_beer_units:<3} | "
            f"SOS:{report.share_of_shelf_pct:>5}% | Purity:{purity_str:<6} | "
            f"Score:{report.display_compliance_score:>3}/100 | {report.total_pipeline_latency_ms}ms"
        )

    # Save full structured JSON results
    with open("output/eval_results.json", "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2)

    avg_latency = round(sum(r["total_pipeline_latency_ms"] for r in reports) / len(reports), 1) if reports else 0
    avg_score = round(sum(r["display_compliance_score"] for r in reports) / len(reports), 1) if reports else 0

    print("\n" + "=" * 95)
    print(f"  SUMMARY: Guardrails {neg_pass}/{neg_total} PASSED | Audited {len(reports)}/{len(images)} Store Photos")
    print(f"  Avg End-to-End Latency: {avg_latency}ms (~{round(avg_latency/1000, 2)}s) | Avg Execution Score: {avg_score}/100")
    print("  Full JSON audit log saved to: output/eval_results.json")
    print("=" * 95 + "\n")

if __name__ == "__main__":
    run_benchmark()