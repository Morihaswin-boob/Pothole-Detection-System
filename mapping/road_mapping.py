"""
mapping/road_mapping.py - Module 6: road asset mapping, condition summary, reports.
Stores pothole records in outputs/pothole_records.csv, builds a map (folium) when GPS exists,
and creates a PDF/text road condition report.
"""
from datetime import datetime

import pandas as pd

import config

RECORD_COLUMNS = [
    "pothole_id", "run_id", "timestamp", "source_file", "frame_idx", "time_s",
    "detection_source", "confidence", "bbox", "latitude", "longitude",
    "measurement_basis", "depression_found", "measurement_confidence",
    "width_px", "length_px", "width_cm", "length_cm", "area_cm2",
    "depth_rel_p95", "depth_cm_p95", "volume_cm3", "volume_litres",
    "severity", "priority_index",
]

LIMITATIONS = [
    "Depth Anything V2 produces RELATIVE depth (near/far ordering), not centimetres.",
    "Centimetre depth and volume are reported ONLY when metric/reference depth data (e.g. real LiDAR) was supplied.",
    "Width/length from a scale reference are ESTIMATES and assume a flat road and a reference at the pothole distance.",
    "Camera field of view is an assumption unless the camera is calibrated.",
    "No real LiDAR sensor data is used unless a reference depth file was uploaded; point clouds are otherwise estimated.",
    "Severity classes are illustrative and only given when metric depth is available.",
]


# ------------------------------------------------------------------ storage
def empty_df():
    return pd.DataFrame(columns=RECORD_COLUMNS)


def load_records() -> pd.DataFrame:
    if config.DB_PATH.exists():
        try:
            return pd.read_csv(config.DB_PATH)
        except Exception:
            return empty_df()
    return empty_df()


def add_records(records: list) -> pd.DataFrame:
    """Append new pothole records to the CSV database. Returns the new records as a DataFrame."""
    new = pd.DataFrame(records, columns=RECORD_COLUMNS)
    if len(new):
        old = load_records()
        allrec = pd.concat([old, new], ignore_index=True) if len(old) else new
        allrec.to_csv(config.DB_PATH, index=False)
    return new


def clear_records():
    if config.DB_PATH.exists():
        config.DB_PATH.unlink()


def make_record(pothole_id, run_id, source_file, frame_idx, time_s, det, meas, severity, priority, gps):
    lat, lon = gps if gps else (None, None)
    r = lambda v, n=2: None if v is None else round(float(v), n)
    return {
        "pothole_id": pothole_id, "run_id": run_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_file": source_file, "frame_idx": frame_idx, "time_s": r(time_s, 2),
        "detection_source": det.get("source"), "confidence": r(det.get("confidence"), 3),
        "bbox": ",".join(str(int(v)) for v in det["bbox"]),
        "latitude": None if lat is None else round(lat, 6),
        "longitude": None if lon is None else round(lon, 6),
        "measurement_basis": meas["basis"], "depression_found": meas["depression_found"],
        "measurement_confidence": meas["confidence"],
        "width_px": r(meas["width_px"], 1), "length_px": r(meas["length_px"], 1),
        "width_cm": r(meas["width_cm"], 1), "length_cm": r(meas["length_cm"], 1),
        "area_cm2": r(meas["area_cm2"], 1),
        "depth_rel_p95": r(meas["depth_rel_p95"], 4), "depth_cm_p95": r(meas["depth_cm_p95"], 2),
        "volume_cm3": r(meas["volume_cm3"], 1), "volume_litres": r(meas["volume_litres"], 3),
        "severity": severity, "priority_index": priority,
    }


# ------------------------------------------------------------------ summary
def summarize(df: pd.DataFrame) -> dict:
    n = len(df)
    if n == 0:
        return {"total": 0, "with_gps": 0, "metric": 0, "estimated": 0, "high": 0, "medium": 0, "low": 0,
                "frames": 0, "rating": "Good - no potholes detected in the analysed images/frames"}
    sev = df["severity"].astype(str)
    high, med, low = (sev == "High").sum(), (sev == "Medium").sum(), (sev == "Low").sum()
    metric = int((df["measurement_basis"] == "measured_reference_depth").sum())
    frames = int(df.groupby(["run_id", "frame_idx"]).ngroups)
    if high > 0 or n >= 5:
        rating = "Poor - priority inspection recommended"
    elif med > 0 or n >= 2:
        rating = "Fair - repair planning recommended"
    else:
        rating = "Fair (minor) - monitor"
    return {"total": int(n), "with_gps": int(df["latitude"].notna().sum()), "metric": metric,
            "estimated": int(n - metric), "high": int(high), "medium": int(med), "low": int(low),
            "frames": frames, "rating": rating}


def _fmt(v, unit="", nd=1, na="N/A"):
    if v is None or pd.isna(v):
        return na
    return f"{float(v):.{nd}f}{unit}"


def row_dimensions(r) -> str:
    if pd.notna(r.get("width_cm")) and pd.notna(r.get("length_cm")):
        tag = "" if r.get("measurement_basis") == "measured_reference_depth" else " (est.)"
        return f"{_fmt(r['length_cm'])} x {_fmt(r['width_cm'])} cm{tag}"
    if pd.notna(r.get("length_px")):
        return f"{_fmt(r['length_px'], nd=0)} x {_fmt(r['width_px'], nd=0)} px (uncalibrated)"
    return "N/A"


def row_depth(r) -> str:
    if pd.notna(r.get("depth_cm_p95")):
        return f"{_fmt(r['depth_cm_p95'], ' cm', 1)} (measured)"
    if pd.notna(r.get("depth_rel_p95")):
        return f"{_fmt(r['depth_rel_p95'], ' rel.units', 3)} (relative)"
    return "N/A"


def row_volume(r) -> str:
    if pd.notna(r.get("volume_litres")):
        return f"{_fmt(r['volume_litres'], ' L', 2)}"
    return "N/A (needs metric data)"


def display_table(df: pd.DataFrame) -> pd.DataFrame:
    """Human-friendly table for the dashboard."""
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "ID": r["pothole_id"],
            "Confidence": "manual" if r["detection_source"] == "manual" else _fmt(r["confidence"], nd=2),
            "Length x Width": row_dimensions(r),
            "Depth": row_depth(r),
            "Volume": row_volume(r),
            "Basis": "MEASURED (reference depth)" if r["measurement_basis"] == "measured_reference_depth"
                     else "ESTIMATE",
            "Severity": r["severity"],
            "Priority idx": r["priority_index"],
            "Lat": r["latitude"], "Lon": r["longitude"],
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ map
def build_map(df: pd.DataFrame):
    """Folium map of potholes that have GPS coordinates, or None."""
    g = df.dropna(subset=["latitude", "longitude"]) if len(df) else df
    if len(g) == 0:
        return None
    import folium
    m = folium.Map(location=[g["latitude"].mean(), g["longitude"].mean()], zoom_start=17, control_scale=True)
    colors = {"High": "red", "Medium": "orange", "Low": "green"}
    for _, r in g.iterrows():
        sev = str(r["severity"])
        color = colors.get(sev, "blue")
        popup = (f"<b>{r['pothole_id']}</b><br>Severity: {sev}<br>Size: {row_dimensions(r)}<br>"
                 f"Depth: {row_depth(r)}<br>Basis: {r['measurement_basis']}")
        folium.CircleMarker([r["latitude"], r["longitude"]], radius=8, color=color, fill=True,
                            fill_opacity=0.8, popup=folium.Popup(popup, max_width=260)).add_to(m)
    return m


# ------------------------------------------------------------------ report
def build_report_text(df: pd.DataFrame, source_name: str, depth_model: str, calibration_text: str) -> str:
    s = summarize(df)
    lines = [
        "ROAD CONDITION REPORT - Pothole Depth Estimation & Road Asset Mapping",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Source file: {source_name}",
        f"Depth model: {depth_model}",
        f"Calibration: {calibration_text}",
        "",
        "SUMMARY",
        f"  Frames/images with potholes : {s['frames']}",
        f"  Potholes detected           : {s['total']}",
        f"  With GPS location           : {s['with_gps']}",
        f"  Measured (reference depth)  : {s['metric']}",
        f"  Estimates only              : {s['estimated']}",
        f"  Severity  High/Medium/Low   : {s['high']}/{s['medium']}/{s['low']}",
        f"  Overall road condition      : {s['rating']}",
        "",
        "POTHOLES",
    ]
    for _, r in df.iterrows():
        lines.append(f"  {r['pothole_id']}: size {row_dimensions(r)}; depth {row_depth(r)}; "
                     f"volume {row_volume(r)}; severity {r['severity']}; "
                     f"GPS {r['latitude']},{r['longitude']}" if pd.notna(r["latitude"])
                     else f"  {r['pothole_id']}: size {row_dimensions(r)}; depth {row_depth(r)}; "
                          f"volume {row_volume(r)}; severity {r['severity']}; GPS not available")
    lines += ["", "LIMITATIONS"] + [f"  - {t}" for t in LIMITATIONS]
    return "\n".join(lines)


def _latin(text) -> str:
    """fpdf core fonts only support latin-1."""
    return str(text).encode("latin-1", "replace").decode("latin-1")


def build_pdf_report(df, source_name, depth_model, calibration_text, image_paths=()) -> bytes:
    """Create the downloadable PDF report. Returns bytes."""
    from fpdf import FPDF

    s = summarize(df)
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def line(txt, size=10, bold=False, h=6):
        pdf.set_font("Helvetica", "B" if bold else "", size)
        pdf.multi_cell(0, h, _latin(txt), new_x="LMARGIN", new_y="NEXT")

    line("Road Condition Report", 18, True, 10)
    line("LiDAR-Camera Sensor Fusion for Pothole Depth Estimation & Road Asset Mapping", 10, False)
    line(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}   Source: {source_name}", 9)
    line(f"Depth model: {depth_model}", 9)
    line(f"Calibration: {calibration_text}", 9)
    pdf.ln(3)

    line("Summary", 13, True, 8)
    for k, v in [("Frames/images with potholes", s["frames"]), ("Potholes detected", s["total"]),
                 ("With GPS location", s["with_gps"]), ("Measured with reference depth", s["metric"]),
                 ("Estimates only", s["estimated"]),
                 ("Severity High / Medium / Low", f"{s['high']} / {s['medium']} / {s['low']}"),
                 ("Overall road condition", s["rating"])]:
        line(f"{k}: {v}")
    pdf.ln(3)

    line("Pothole details", 13, True, 8)
    widths = [26, 18, 48, 40, 20, 38]
    heads = ["ID", "Conf.", "Length x Width", "Depth", "Volume", "Severity"]
    pdf.set_font("Helvetica", "B", 8)
    for w, h in zip(widths, heads):
        pdf.cell(w, 6, h, border=1)
    pdf.ln()
    pdf.set_font("Helvetica", "", 7)
    for _, r in df.iterrows():
        conf = "manual" if r["detection_source"] == "manual" else _fmt(r["confidence"], nd=2)
        vals = [r["pothole_id"], conf, row_dimensions(r), row_depth(r), row_volume(r), str(r["severity"])]
        for w, v in zip(widths, vals):
            pdf.cell(w, 6, _latin(v)[: int(w / 1.7)], border=1)
        pdf.ln()
        if pd.notna(r["latitude"]):
            pdf.set_font("Helvetica", "I", 7)
            pdf.cell(0, 5, _latin(f"   GPS: {r['latitude']}, {r['longitude']}   Basis: {r['measurement_basis']}"),
                     new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 7)
    pdf.ln(3)

    line("Limitations (please read)", 13, True, 8)
    for t in LIMITATIONS:
        line(f"- {t}", 9, False, 5)

    for p in list(image_paths)[:6]:
        try:
            pdf.add_page()
            line(str(p.name if hasattr(p, "name") else p), 9)
            pdf.image(str(p), w=180)
        except Exception:
            pass
    return bytes(pdf.output())
