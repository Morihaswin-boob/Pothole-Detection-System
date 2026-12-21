"""
app.py - Module 7: Streamlit dashboard (the main file you run).
Run with:  streamlit run app.py
"""
import io
import json
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import config
from utils.image_processing import (decode_image, resize_max_side, bgr_to_rgb, save_bytes_to_temp,
                                    extract_frames, draw_detections, extract_exif_gps,
                                    load_gps_track, gps_at_time)
from detection.pothole_detector import PotholeDetector, manual_detection
from depth.depth_estimator import DepthEstimator, colorize_depth, save_depth_figure
from reconstruction.point_cloud import (build_point_cloud, clean_with_open3d, save_ply, pcd_to_numpy,
                                        make_plotly_figure, save_preview_png, LABEL_MONO, LABEL_METRIC)
from measurement.pothole_measurement import (intrinsics_from_fov, measure_pothole, classify_severity,
                                             assign_priority, BASIS_METRIC, BASIS_TEXT)
from mapping import road_mapping as rm

st.set_page_config(page_title="Pothole Depth & Road Asset Mapping", page_icon="🛣️", layout="wide")


# ====================================================================== cached model loaders
@st.cache_resource(show_spinner="Loading YOLOv11 pothole model...")
def load_detector(path: str):
    return PotholeDetector(path)


@st.cache_resource(show_spinner="Loading Depth Anything V2 (first run downloads the model, please wait)...")
def load_depth_model(model_id: str):
    return DepthEstimator(model_id)


# ====================================================================== sidebar
def sidebar():
    st.sidebar.title("Settings")
    s = {}
    st.sidebar.subheader("Detection")
    s["weights_ok"] = config.YOLO_WEIGHTS.exists()
    if s["weights_ok"]:
        st.sidebar.success(f"YOLO weights found: {config.YOLO_WEIGHTS.name}")
    else:
        st.sidebar.warning("No YOLO weights at models/best.pt. Use 'manual region' below to test, "
                           "or add pothole weights (see README).")
    s["conf"] = st.sidebar.slider("Confidence threshold", 0.05, 0.95, config.DEFAULT_CONFIDENCE, 0.05)
    s["manual"] = st.sidebar.checkbox("Use MANUAL region instead of YOLO (testing only)",
                                      value=not s["weights_ok"])
    if s["manual"]:
        st.sidebar.caption("Orange box = manual region, NOT an AI detection.")
        s["mx"] = st.sidebar.slider("Region left (% of width)", 0, 95, 35)
        s["my"] = st.sidebar.slider("Region top (% of height)", 0, 95, 60)
        s["mw"] = st.sidebar.slider("Region width (%)", 3, 80, 20)
        s["mh"] = st.sidebar.slider("Region height (%)", 3, 80, 15)

    st.sidebar.subheader("Depth model")
    s["depth_name"] = st.sidebar.selectbox("Depth Anything V2 size", list(config.DEPTH_MODELS.keys()))

    st.sidebar.subheader("Video")
    s["interval"] = st.sidebar.number_input("Take one frame every (seconds)", 0.2, 30.0,
                                            config.DEFAULT_FRAME_INTERVAL_S, 0.2)
    s["max_frames"] = st.sidebar.number_input("Maximum frames", 1, 60, config.DEFAULT_MAX_FRAMES, 1)

    st.sidebar.subheader("Camera & calibration")
    s["hfov"] = st.sidebar.slider("Horizontal field of view (deg) - ASSUMED", 40, 120,
                                  int(config.DEFAULT_HFOV_DEG))
    s["calib"] = st.sidebar.radio("Scale calibration (monocular images)",
                                  ["None (relative only)", "Known reference length"])
    s["cm_per_px_orig"] = None
    if s["calib"] == "Known reference length":
        ref_cm = st.sidebar.number_input("Real length of reference object (cm)", 1.0, 5000.0, 30.0)
        ref_px = st.sidebar.number_input("Its length in the ORIGINAL image (pixels)", 1.0, 20000.0, 100.0)
        s["cm_per_px_orig"] = ref_cm / ref_px
        st.sidebar.caption("The reference must lie on the road, at about the same distance as the pothole.")
    s["ref_depth_file"] = st.sidebar.file_uploader(
        "Optional: reference/LiDAR depth (.npy, metres, single image only)", type=["npy"])
    s["exag"] = st.sidebar.slider("3D depth exaggeration (visual only)", 1.0, 10.0, 3.0, 0.5)

    st.sidebar.subheader("GPS (optional)")
    s["use_gps"] = st.sidebar.checkbox("Enter location manually")
    s["lat"] = s["lon"] = None
    if s["use_gps"]:
        s["lat"] = st.sidebar.number_input("Latitude", -90.0, 90.0, 13.0827, format="%.6f")
        s["lon"] = st.sidebar.number_input("Longitude", -180.0, 180.0, 80.2707, format="%.6f")
    s["gps_csv"] = st.sidebar.file_uploader("Video GPS track CSV (time_s, lat, lon)", type=["csv"])

    st.sidebar.divider()
    if st.sidebar.button("Clear stored pothole database"):
        rm.clear_records()
        st.sidebar.success("Database cleared.")
    return s


# ====================================================================== analysis pipeline
def analyze(uploaded, s, progress):
    run_id = time.strftime("%Y%m%d-%H%M%S")
    name = uploaded.name
    data = uploaded.getvalue()
    ext = Path(name).suffix.lower()
    is_video = ext in (".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg")

    # ---- Module 1: input
    gps_fixed, track = None, None
    if is_video:
        tmp = save_bytes_to_temp(data, ext)
        frames = extract_frames(tmp, float(s["interval"]), int(s["max_frames"]))
        if s["gps_csv"] is not None:
            track = load_gps_track(s["gps_csv"].getvalue())
    else:
        frames = [{"frame_idx": 0, "time_s": 0.0, "bgr": decode_image(data)}]
    if s["use_gps"]:
        gps_fixed = (s["lat"], s["lon"])
    elif not is_video:
        gps_fixed = extract_exif_gps(data)

    # ---- load models
    detector = None
    if not s["manual"]:
        detector = load_detector(str(config.YOLO_WEIGHTS))
    depth_model_id = config.DEPTH_MODELS[s["depth_name"]]
    depth_est = load_depth_model(depth_model_id)

    ref_depth = None
    if s["ref_depth_file"] is not None and not is_video:
        ref_depth = np.load(io.BytesIO(s["ref_depth_file"].getvalue())).astype(np.float32)
        if ref_depth.ndim != 2:
            raise ValueError("Reference depth .npy must be a 2D array (height x width) in metres.")

    results, records = [], []
    for fi, fr in enumerate(frames):
        progress.progress(fi / len(frames), text=f"Processing frame {fi + 1}/{len(frames)}")
        img, scale = resize_max_side(fr["bgr"], config.MAX_IMAGE_SIDE)
        H, W = img.shape[:2]
        label = "image" if not is_video else f"frame{fr['frame_idx']:06d}"
        tag = f"{run_id}_{Path(name).stem}_{label}"

        # ---- Module 2: detection
        if s["manual"]:
            dets = manual_detection(img.shape, s["mx"], s["my"], s["mw"], s["mh"])
        else:
            dets = detector.detect(img, conf=s["conf"])
        annotated = draw_detections(img, dets)
        cv2.imwrite(str(config.ANNOTATED_DIR / f"{tag}.jpg"), annotated)

        # ---- Module 3: depth
        depth_rel = depth_est.estimate(img)
        metric = ref_depth is not None
        depth_used = depth_rel
        if metric:
            depth_used = cv2.resize(ref_depth, (W, H), interpolation=cv2.INTER_NEAREST)
        intr = intrinsics_from_fov(W, H, s["hfov"])
        cm_per_px = None
        if s["cm_per_px_orig"] and not metric:
            cm_per_px = s["cm_per_px_orig"] / scale  # reference was measured on the original image

        # GPS for this frame
        gps = gps_fixed
        if track is not None:
            gps = gps_at_time(track, fr["time_s"])

        # ---- Module 5: measurement (+ Module 4: 3D) per pothole
        measurements = [measure_pothole(depth_used, d["bbox"], intr, metric=metric, cm_per_px=cm_per_px)
                        for d in dets]
        priorities = assign_priority(measurements)
        rgb = bgr_to_rgb(img)
        potholes = []
        for pi, (d, m, pr) in enumerate(zip(dets, measurements, priorities), start=1):
            pid = f"P-{run_id}-{fi + 1:02d}{pi:02d}"
            pts, cols = build_point_cloud(rgb, depth_used, intr, d["bbox"], metric=metric,
                                          exaggeration=1.0 if metric else float(s["exag"]))
            ply_path = png_path = None
            if len(pts) > 100:
                try:
                    pcd = clean_with_open3d(pts, cols)
                    ply_path = save_ply(pcd, config.CLOUD_DIR / f"{pid}.ply")
                    pts, cols = pcd_to_numpy(pcd)
                except Exception as e:  # Open3D problem should not stop the app
                    st.warning(f"Open3D step skipped for {pid}: {e}")
                png_path = save_preview_png(pts, cols, config.CLOUD_DIR / f"{pid}.png",
                                            LABEL_METRIC if metric else LABEL_MONO)
            sev = classify_severity(m)
            records.append(rm.make_record(pid, run_id, name, fr["frame_idx"], fr["time_s"], d, m, sev, pr, gps))
            potholes.append({"id": pid, "det": d, "meas": m, "severity": sev, "priority": pr,
                             "points": pts, "colors": cols, "ply": ply_path, "png": png_path})

        depth_png = save_depth_figure(
            depth_used, config.DEPTH_DIR / f"{tag}_depth.png", dets,
            [(p["meas"]["mask"], p["meas"]["mask_origin"]) for p in potholes],
            title=f"Depth map - {label}", metric=metric)
        results.append({"label": label, "time_s": fr["time_s"], "annotated": annotated, "rgb": rgb,
                        "depth_color": colorize_depth(depth_used), "depth_png": depth_png,
                        "dets": dets, "potholes": potholes, "metric": metric, "gps": gps,
                        "annotated_path": str(config.ANNOTATED_DIR / f"{tag}.jpg")})
    progress.progress(1.0, text="Done")

    df = rm.add_records(records)
    calib_text = ("Reference/LiDAR depth supplied (metric)" if ref_depth is not None else
                  (f"Scale reference ({s['cm_per_px_orig']:.4f} cm/px on original image); depth relative only"
                   if s["cm_per_px_orig"] else "None - relative depth only"))
    return {"run_id": run_id, "name": name, "is_video": is_video, "frames": results, "df": df,
            "depth_model": depth_model_id, "calib_text": calib_text}


# ====================================================================== display helpers
def intro_box():
    with st.expander("Important: relative depth vs metric depth / ஆழம் பற்றிய முக்கிய குறிப்பு", expanded=False):
        st.markdown("""
**Relative depth** (what Depth Anything V2 gives): shows which parts of the picture are nearer or farther.
The numbers are *not* centimetres and change from image to image.

**Metric depth**: real distances in metres/cm. It needs a depth sensor (LiDAR/stereo), a camera calibration,
or a known scale reference.

**This app never shows pothole depth in cm or volume from a single camera image.**
Those values appear only if you upload a real reference/LiDAR depth file (`.npy`, metres).
Point clouds from a camera alone are labelled *estimated*, never LiDAR.

**தமிழ்:** Relative depth என்பது "எது அருகில், எது தொலைவில்" என்பதை மட்டும் காட்டும்; அது செ.மீ. அல்ல.
உண்மையான செ.மீ. ஆழம் மற்றும் கன அளவுக்கு LiDAR / reference depth தரவு தேவை.
        """)


def pothole_label(p):
    return f"{p['id']}  (conf {p['det']['confidence']:.2f})" if p["det"]["confidence"] is not None \
        else f"{p['id']}  (manual region)"


def show_results(res, s):
    frames = res["frames"]
    df = res["df"]
    n_pot = len(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Frames analysed", len(frames))
    c2.metric("Potholes detected", n_pot)
    c3.metric("With GPS", int(df["latitude"].notna().sum()) if n_pot else 0)
    c4.metric("Metric (reference) measurements",
              int((df["measurement_basis"] == BASIS_METRIC).sum()) if n_pot else 0)

    idx = 0
    if len(frames) > 1:
        idx = st.select_slider("Select frame", options=list(range(len(frames))),
                               format_func=lambda i: f"{frames[i]['label']} ({frames[i]['time_s']:.1f}s)")
    fr = frames[idx]

    tabs = st.tabs(["1 Detection", "2 Depth map", "3 3D point cloud", "4 Measurements",
                    "5 Road condition & map", "6 Report"])

    with tabs[0]:
        st.image(bgr_to_rgb(fr["annotated"]), use_container_width=True)
        st.write(f"**Potholes in this frame: {len(fr['dets'])}**")
        for i, d in enumerate(fr["dets"], 1):
            if d["confidence"] is None:
                st.write(f"#{i}: manual region (not an AI detection)")
            else:
                st.write(f"#{i}: confidence {d['confidence']:.2f}")
        if not fr["dets"]:
            st.info("No potholes detected. Try lowering the confidence threshold.")

    with tabs[1]:
        st.caption("Metric depth from the uploaded reference file." if fr["metric"] else
                   "Relative depth (0 = near, 1 = far). NOT centimetres.")
        a, b = st.columns(2)
        a.image(fr["rgb"], caption="Input", use_container_width=True)
        b.image(fr["depth_color"], caption="Depth map (colour)", use_container_width=True)
        st.image(fr["depth_png"], caption="Depth map with colour bar, boxes (cyan) and pothole outlines (green)",
                 use_container_width=True)
        with open(fr["depth_png"], "rb") as f:
            st.download_button("Download depth map image", f.read(), file_name=Path(fr["depth_png"]).name,
                               mime="image/png")

    with tabs[2]:
        st.warning(LABEL_METRIC if fr["metric"] else LABEL_MONO)
        if not fr["potholes"]:
            st.info("No pothole to reconstruct in this frame.")
        else:
            p = st.selectbox("Pothole", fr["potholes"], format_func=pothole_label)
            if len(p["points"]) == 0:
                st.info("Not enough valid depth points for a 3D view.")
            else:
                if not fr["metric"]:
                    st.caption("Shape only. Axes are in arbitrary units and depth is exaggerated "
                               f"x{s['exag']:.1f} (sidebar). Do not read real sizes from this view.")
                st.plotly_chart(make_plotly_figure(p["points"], p["colors"], p["id"]), use_container_width=True)
                d1, d2 = st.columns(2)
                if p["ply"]:
                    with open(p["ply"], "rb") as f:
                        d1.download_button("Download .ply point cloud", f.read(), file_name=Path(p["ply"]).name)
                if p["png"]:
                    with open(p["png"], "rb") as f:
                        d2.download_button("Download 3D preview (PNG)", f.read(), file_name=Path(p["png"]).name,
                                           mime="image/png")
                st.caption(f"Saved in: {config.CLOUD_DIR}. Open in desktop viewer: "
                           "python view_point_cloud.py <file.ply>")

    with tabs[3]:
        if not fr["potholes"]:
            st.info("No potholes in this frame.")
        for p in fr["potholes"]:
            m = p["meas"]
            with st.expander(f"{p['id']} - severity: {p['severity']} - priority index {p['priority']}",
                             expanded=True):
            
                (st.success if m["basis"] == BASIS_METRIC else st.warning)(BASIS_TEXT[m["basis"]])
                cols = st.columns(4)
                if m["width_cm"] is not None:
                    tag = "" if m["basis"] == BASIS_METRIC else " (est.)"
                    cols[0].metric("Length" + tag, f"{m['length_cm']:.1f} cm")
                    cols[1].metric("Width" + tag, f"{m['width_cm']:.1f} cm")
                elif m["width_px"] is not None:
                    cols[0].metric("Length (pixels)", f"{m['length_px']:.0f} px")
                    cols[1].metric("Width (pixels)", f"{m['width_px']:.0f} px")
                if m["depth_cm_p95"] is not None:
                    cols[2].metric("Depth (measured)", f"{m['depth_cm_p95']:.1f} cm")
                    cols[3].metric("Volume (measured)", f"{m['volume_litres']:.2f} L")
                elif m["depth_rel_p95"] is not None:
                    cols[2].metric("Relative depth", f"{m['depth_rel_p95']:.3f}")
                    cols[3].metric("Volume", "N/A")
                st.write(f"Measurement confidence: **{m['confidence']}**"
                         + (f"  (depression/noise ratio {m['snr']:.1f})" if m["snr"] else ""))
                for n in m["notes"]:
                    st.caption("- " + n)
        if n_pot:
            st.subheader("All potholes in this run")
            st.dataframe(rm.display_table(df), use_container_width=True, hide_index=True)

    with tabs[4]:
        summ = rm.summarize(df)
        st.subheader(f"Overall road condition: {summ['rating']}")
        st.write(f"High / Medium / Low severity: **{summ['high']} / {summ['medium']} / {summ['low']}**  "
                 f"(severity is only assigned when metric depth is available)")
        st.caption("Rating is a simple illustrative rule: any 'High' or 5+ potholes = Poor; any 'Medium' or 2+ = Fair.")
        show_all = st.checkbox("Show all stored potholes (database) on the map", value=False)
        map_df = rm.load_records() if show_all else df
        fmap = rm.build_map(map_df)
        if fmap is None:
            st.info("No GPS coordinates available. Use a geotagged photo, enter a location in the sidebar, "
                    "or upload a GPS track CSV for videos.")
        else:
            from streamlit_folium import st_folium
            st_folium(fmap, height=450, use_container_width=True, returned_objects=[])
        st.caption(f"Pothole records are stored in: {config.DB_PATH}")

    with tabs[5]:
        text = rm.build_report_text(df, res["name"], res["depth_model"], res["calib_text"])
        st.text(text)
        imgs = []
        for f in frames:
            imgs += [f["annotated_path"], f["depth_png"]]
        d1, d2, d3, d4 = st.columns(4)
        try:
            pdf_bytes = rm.build_pdf_report(df, res["name"], res["depth_model"], res["calib_text"], imgs)
            (config.REPORT_DIR / f"report_{res['run_id']}.pdf").write_bytes(pdf_bytes)
            d1.download_button("Download PDF report", pdf_bytes, file_name=f"road_report_{res['run_id']}.pdf",
                               mime="application/pdf")
        except Exception as e:
            d1.error(f"PDF creation failed: {e}")
        d2.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"),
                           file_name=f"potholes_{res['run_id']}.csv", mime="text/csv")
        d3.download_button("Download JSON", df.to_json(orient="records", indent=2).encode("utf-8"),
                           file_name=f"potholes_{res['run_id']}.json", mime="application/json")
        d4.download_button("Download text report", text.encode("utf-8"),
                           file_name=f"road_report_{res['run_id']}.txt", mime="text/plain")


# ====================================================================== main
def main():
    st.title("🛣️ Pothole Depth Estimation & Road Asset Mapping")
    st.caption("Camera-based 3D perception for smart infrastructure | YOLOv11 + Depth Anything V2 + Open3D. "
               "Monocular camera pipeline - no real LiDAR is used unless you upload reference depth data.")
    intro_box()
    s = sidebar()

    uploaded = st.file_uploader("Upload a road image or dashcam video",
                                type=["jpg", "jpeg", "png", "bmp", "webp", "mp4", "avi", "mov", "mkv"])
    if uploaded is not None:
        ext = Path(uploaded.name).suffix.lower()
        if ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            st.image(uploaded.getvalue(), caption="Uploaded image", width=420)
        else:
            st.video(uploaded.getvalue())

    if st.button("Run analysis", type="primary", disabled=uploaded is None):
        bar = st.progress(0.0, text="Starting...")
        try:
            st.session_state["result"] = analyze(uploaded, s, bar)
            st.session_state["settings"] = s
        except FileNotFoundError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.exception(e)
        bar.empty()

    if "result" in st.session_state:
        st.divider()
        show_results(st.session_state["result"], st.session_state.get("settings", s))


if __name__ == "__main__":
    main()
