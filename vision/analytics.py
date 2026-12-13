from pydantic import BaseModel
from vision.classifier import VisionAuditRaw
from vision.quality_and_geo_gate import GateResult

class CommercialAuditReport(BaseModel):
    outlet_id: str
    asset_type: str
    branded_asset_owner: str
    gate_passed: bool
    distance_meters: float | None
    abi_beer_units: int
    competitor_beer_units: int
    total_beer_units: int
    share_of_shelf_pct: float
    eye_level_abi_share_pct: float | None
    cooler_purity_pct: float | None
    cooler_purity_breach: bool
    display_compliance_score: int
    posm_detected: list[str]
    visible_prices: list[str]
    out_of_stock_gaps: int
    commercial_alerts: list[str]
    executive_notes: str
    total_pipeline_latency_ms: float

def compute_commercial_kpis(
    outlet_id: str,
    gate: GateResult,
    raw: VisionAuditRaw,
    yolo_latency_ms: float,
    vlm_latency_ms: float,
) -> CommercialAuditReport:
    abi_units = sum(i.count for i in raw.items if i.ownership == "AB_INBEV")
    comp_units = sum(i.count for i in raw.items if i.ownership == "COMPETITOR")
    non_beer_units = sum(i.count for i in raw.items if i.ownership == "NON_BEER")
    total_beer = abi_units + comp_units

    sos_pct = round((abi_units / total_beer) * 100, 1) if total_beer > 0 else 0.0

    # Eye-Level Share of Shelf (Golden Zone)
    eye_abi = sum(i.count for i in raw.items if i.ownership == "AB_INBEV" and i.shelf_zone == "EYE_LEVEL")
    eye_total = sum(i.count for i in raw.items if i.ownership in ("AB_INBEV", "COMPETITOR") and i.shelf_zone == "EYE_LEVEL")
    eye_share = round((eye_abi / eye_total) * 100, 1) if eye_total > 0 else None

    # Cooler Purity % (Critical for AB InBev-funded coolers)
    cooler_purity_pct = None
    cooler_breach = False
    is_abi_cooler = raw.asset_type == "BRANDED_COOLER" and "ab inbev" in raw.branded_asset_owner.lower()
    if is_abi_cooler:
        all_cooler_units = abi_units + comp_units + non_beer_units
        cooler_purity_pct = round((abi_units / all_cooler_units) * 100, 1) if all_cooler_units > 0 else 0.0
        if comp_units > 0 or non_beer_units > 0:
            cooler_breach = True

    # Display / Execution Compliance Score (0-100)
    score = 0
    if abi_units > 0:
        score += 40
    if len(raw.posm_detected) > 0:
        score += 25
    if len(raw.visible_prices) > 0:
        score += 15
    if raw.out_of_stock_gaps == 0:
        score += 20
    if cooler_breach:
        score = max(0, score - 30)

    # Actionable Commercial Alerts
    alerts = []
    if cooler_breach:
        alerts.append(f"COOLER_PURITY_BREACH: Non-AB InBev products detected inside {raw.branded_asset_owner} cooler (Purity={cooler_purity_pct}%).")
    if raw.out_of_stock_gaps > 0:
        alerts.append(f"OOS_GAP_DETECTED: {raw.out_of_stock_gaps} empty facing gap(s) observed.")
    if len(raw.visible_prices) == 0:
        alerts.append("MISSING_PRICE_TAG: No consumer price communication detected.")
    if comp_units > 0 and raw.asset_type == "FLOOR_DISPLAY":
        alerts.append(f"COMPETITOR_ADJACENCY: {comp_units} competitor unit(s)/crate(s) visible near display.")

    total_ms = round(gate.latency_ms + yolo_latency_ms + vlm_latency_ms, 2)

    return CommercialAuditReport(
        outlet_id=outlet_id,
        asset_type=raw.asset_type,
        branded_asset_owner=raw.branded_asset_owner,
        gate_passed=gate.passed,
        distance_meters=gate.distance_meters,
        abi_beer_units=abi_units,
        competitor_beer_units=comp_units,
        total_beer_units=total_beer,
        share_of_shelf_pct=sos_pct,
        eye_level_abi_share_pct=eye_share,
        cooler_purity_pct=cooler_purity_pct,
        cooler_purity_breach=cooler_breach,
        display_compliance_score=score,
        posm_detected=raw.posm_detected,
        visible_prices=raw.visible_prices,
        out_of_stock_gaps=raw.out_of_stock_gaps,
        commercial_alerts=alerts,
        executive_notes=raw.executive_notes,
        total_pipeline_latency_ms=total_ms,
    )