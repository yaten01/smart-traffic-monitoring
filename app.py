"""Streamlit front end for the Smart Traffic Monitoring System.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import pandas as pd
import plotly.express as px
import streamlit as st

from src import analytics
from src.congestion import CongestionThresholds
from src.detector import AVAILABLE_MODELS, VehicleDetector
from src.utils import (
    MAX_UPLOAD_MB,
    SUPPORTED_EXTENSIONS,
    VEHICLE_CLASSES,
    TrafficMonitorError,
    make_output_path,
    read_first_frame,
    read_video_info,
    remove_file_quietly,
    save_uploaded_video,
    scaled_size,
    validate_video_upload,
)
from src.vehicle_counter import DIRECTIONS
from src.video_processor import (
    ProcessingResult,
    ProcessingSettings,
    build_geometry,
    draw_guides,
    process_video,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("app")

ACCENT = "#2A6F6B"
CLASS_COLORS = {"car": "#2A6F6B", "motorcycle": "#B7791F", "bus": "#44546A", "truck": "#A23E3E"}
DIRECTION_LABELS = {"both": "Both directions", "down": "Downward only", "up": "Upward only"}


@dataclass
class ResultBundle:
    """Everything the page needs to show one finished run."""

    source_name: str
    result: ProcessingResult
    settings: ProcessingSettings
    interval_s: int
    events_df: pd.DataFrame
    samples_df: pd.DataFrame
    report_df: pd.DataFrame
    summary: analytics.TrafficSummary


@dataclass
class RunConfig:
    settings: ProcessingSettings
    model_name: str
    image_size: int
    interval_s: int


@st.cache_resource(show_spinner="Loading YOLO model...")
def get_detector(weights_name: str, image_size: int) -> VehicleDetector:
    return VehicleDetector(weights_name, image_size)


# --- upload handling -----------------------------------------------------------------------


def handle_upload(uploaded) -> Path | None:
    """Save a new upload to disk once and return its path (None if unusable)."""
    state = st.session_state
    if uploaded is None:
        remove_file_quietly(state.pop("upload_path", None))
        state.pop("upload_key", None)
        state.pop("upload_error", None)
        return None

    key = (uploaded.name, uploaded.size)
    if state.get("upload_key") != key:
        remove_file_quietly(state.get("upload_path"))
        state.update(upload_key=key, upload_path=None, upload_error=None)
        state.pop("bundle", None)
        try:
            validate_video_upload(uploaded.name, uploaded.size)
            path = save_uploaded_video(uploaded.getvalue(), uploaded.name)
            try:
                read_video_info(path)
            except TrafficMonitorError:
                remove_file_quietly(path)
                raise
            state["upload_path"] = path
        except TrafficMonitorError as exc:
            state["upload_error"] = str(exc)

    if state.get("upload_error"):
        st.error(state["upload_error"])
    return state.get("upload_path")


# --- configuration panel -------------------------------------------------------------------


def render_configuration() -> RunConfig | None:
    """Draw the settings widgets. Returns None when the settings are invalid."""
    st.markdown("**Configuration**")
    model_name = st.selectbox("Model", AVAILABLE_MODELS, help="yolov8n is the fastest on CPU.")
    confidence = st.slider("Confidence threshold", 0.05, 0.95, 0.35, 0.05)
    class_labels = st.multiselect(
        "Vehicle classes", list(VEHICLE_CLASSES.values()), default=list(VEHICLE_CLASSES.values())
    )

    st.markdown("**Counting line and road region**")
    direction = st.selectbox("Count direction", DIRECTIONS, format_func=DIRECTION_LABELS.get)
    line_position = st.slider("Counting line position (% from top)", 5, 95, 60, 5)
    region_top = st.slider("Road region starts at (% from top)", 0, 90, 40, 5)

    st.markdown("**Processing**")
    image_size = st.selectbox("Inference size (px)", [320, 480, 640], index=2, help="Smaller is faster, less accurate.")
    max_width = st.selectbox(
        "Maximum frame width (px)", [640, 960, 1280, 0], index=1,
        format_func=lambda v: "Original" if v == 0 else str(v),
    )
    max_seconds = st.number_input(
        "Process only the first N seconds (0 = all)", min_value=0, max_value=36000, value=0, step=10
    )
    interval_s = st.selectbox("Statistics interval (s)", [5, 10, 30, 60], index=1)

    with st.expander("Congestion thresholds"):
        moderate_occ = st.number_input("Moderate: occupancy (%)", 1.0, 99.0, 10.0, 1.0)
        high_occ = st.number_input("High: occupancy (%)", 1.0, 100.0, 25.0, 1.0)
        moderate_veh = st.number_input("Moderate: vehicles in region", 1, 500, 6)
        high_veh = st.number_input("High: vehicles in region", 1, 500, 12)

    if not class_labels:
        st.error("Select at least one vehicle class.")
        return None
    try:
        thresholds = CongestionThresholds(moderate_occ / 100, high_occ / 100, moderate_veh, high_veh)
    except ValueError as exc:
        st.error(str(exc))
        return None

    names_to_ids = {name: class_id for class_id, name in VEHICLE_CLASSES.items()}
    settings = ProcessingSettings(
        confidence=confidence,
        class_ids=tuple(names_to_ids[name] for name in class_labels),
        max_width=max_width,
        max_seconds=float(max_seconds),
        line_position=line_position / 100,
        direction=direction,
        region_top=region_top / 100,
        thresholds=thresholds,
    )
    return RunConfig(settings, model_name, image_size, interval_s)


# --- video workspace -----------------------------------------------------------------------


def render_input_section(upload_path: Path, settings: ProcessingSettings) -> None:
    video_col, preview_col = st.columns(2)
    with video_col:
        st.caption("Original video")
        st.video(upload_path)
    with preview_col:
        st.caption("Counting line (solid) and road region (outline)")
        try:
            frame = read_first_frame(upload_path)
            size = scaled_size(frame.shape[1], frame.shape[0], settings.max_width)
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            line, region = build_geometry(size[0], size[1], settings)
            draw_guides(frame, line, region)
            st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        except (TrafficMonitorError, ValueError) as exc:
            st.error(str(exc))


def run_processing(upload_path: Path, source_name: str, config: RunConfig, area) -> None:
    """Process the video, showing progress in `area`, and store the outcome in session state."""
    progress_bar = area.progress(0.0, text="Loading model...")
    live_frame = area.empty()

    def on_progress(done: int, total: int, fps: float, preview) -> None:
        fraction = min(done / total, 1.0) if total else 0.0
        suffix = f" of {total}" if total else ""
        progress_bar.progress(fraction, text=f"Frame {done}{suffix}  |  {fps:.1f} FPS")
        live_frame.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))

    try:
        detector = get_detector(config.model_name, config.image_size)
        result = process_video(
            upload_path, make_output_path(source_name), detector, config.settings, progress_callback=on_progress
        )
    except (TrafficMonitorError, ValueError) as exc:
        area.error(str(exc))
        return
    except Exception:
        logger.exception("Unexpected failure while processing %s", source_name)
        area.error("Processing failed unexpectedly. The technical details are in the terminal running Streamlit.")
        return
    finally:
        progress_bar.empty()
        live_frame.empty()

    events_df = analytics.events_to_dataframe(result.events, result.source_info.fps)
    samples_df = analytics.samples_to_dataframe(result.samples)
    st.session_state["bundle"] = ResultBundle(
        source_name=source_name,
        result=result,
        settings=config.settings,
        interval_s=config.interval_s,
        events_df=events_df,
        samples_df=samples_df,
        report_df=analytics.build_interval_report(
            events_df, samples_df, result.duration_s, config.interval_s, result.class_names
        ),
        summary=analytics.summarize(
            events_df, samples_df, result.class_names, result.average_fps, result.duration_s
        ),
    )


def render_processed_video(bundle: ResultBundle | None) -> None:
    if bundle is None:
        st.caption("No processed video yet. Upload a video and press Start processing.")
        return
    result = bundle.result
    for note in result.notes:
        st.warning(note)
    if result.browser_compatible:
        st.video(result.output_path)
    st.download_button(
        "Download processed video",
        data=result.output_path.read_bytes(),
        file_name=result.output_path.name,
        mime="video/mp4",
    )


# --- analytics -----------------------------------------------------------------------------


def counts_chart(bundle: ResultBundle):
    report = bundle.report_df
    figure = px.bar(
        report,
        x="interval_start_s",
        y=bundle.result.class_names,
        color_discrete_map=CLASS_COLORS,
        labels={"value": "Vehicles counted", "interval_start_s": "Video time (s)", "variable": ""},
        title=f"Vehicles counted per {bundle.interval_s} s",
    )
    figure.update_layout(template="simple_white", height=300, margin=dict(l=10, r=10, t=40, b=10), bargap=0.15)
    return figure


def occupancy_chart(bundle: ResultBundle):
    samples = analytics.downsample_for_chart(bundle.samples_df).copy()
    samples["occupancy_percent"] = samples["occupancy"] * 100
    figure = px.line(
        samples,
        x="time_s",
        y="occupancy_percent",
        labels={"time_s": "Video time (s)", "occupancy_percent": "Road occupancy (%)"},
        title="Estimated road occupancy",
    )
    figure.update_traces(line_color=ACCENT)
    thresholds = bundle.settings.thresholds
    for value, label in ((thresholds.moderate_occupancy, "Moderate"), (thresholds.high_occupancy, "High")):
        figure.add_hline(y=value * 100, line_dash="dot", line_color="#888888", annotation_text=label)
    figure.update_layout(template="simple_white", height=300, margin=dict(l=10, r=10, t=40, b=10))
    return figure


def render_analytics(bundle: ResultBundle) -> None:
    summary = bundle.summary
    st.markdown(f"**Analytics** - {bundle.source_name}")

    total_col, fps_col, final_col, common_col = st.columns(4)
    total_col.metric("Vehicles counted", summary.total_count)
    fps_col.metric("Processing speed", f"{summary.average_fps:.1f} FPS")
    final_col.metric("Congestion at end", summary.final_congestion)
    common_col.metric("Most common level", summary.dominant_congestion)
    st.caption(
        f"{summary.processed_frames} frames ({summary.duration_s:.1f} s of video) processed. "
        "Congestion is a rough estimate from vehicle count and box coverage inside the road region."
    )

    chart_left, chart_right = st.columns(2)
    chart_left.plotly_chart(counts_chart(bundle))
    chart_right.plotly_chart(occupancy_chart(bundle))

    table_left, table_right = st.columns(2)
    with table_left:
        st.caption("Count by vehicle class")
        st.dataframe(
            pd.DataFrame({"Class": list(summary.counts_by_class), "Count": list(summary.counts_by_class.values())}),
            hide_index=True,
        )
    with table_right:
        st.caption("Share of processed frames at each congestion level")
        st.dataframe(
            pd.DataFrame(
                {"Level": list(summary.congestion_share), "Frames (%)": list(summary.congestion_share.values())}
            ),
            hide_index=True,
        )

    with st.expander("Interval table"):
        st.dataframe(bundle.report_df, hide_index=True)

    csv_left, csv_right = st.columns(2)
    csv_left.download_button(
        "Download interval statistics (CSV)",
        analytics.to_csv_bytes(bundle.report_df),
        file_name=f"{bundle.result.output_path.stem}_statistics.csv",
        mime="text/csv",
    )
    csv_right.download_button(
        "Download crossing events (CSV)",
        analytics.to_csv_bytes(bundle.events_df),
        file_name=f"{bundle.result.output_path.stem}_events.csv",
        mime="text/csv",
    )


# --- page ----------------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="Smart Traffic Monitoring System", layout="wide")
    st.markdown(
        "<style>.block-container{padding-top:1.5rem;} h2{font-size:1.5rem;}</style>", unsafe_allow_html=True
    )
    st.markdown("## Smart Traffic Monitoring System")
    st.caption("Vehicle Detection, Tracking and Congestion Analysis")

    workspace, configuration = st.columns([2.2, 1])

    with workspace:
        extensions = [ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS]
        uploaded = st.file_uploader(f"Traffic video (max {MAX_UPLOAD_MB} MB)", type=extensions)
        upload_path = handle_upload(uploaded)

    with configuration:
        config = render_configuration()
        start_clicked = st.button(
            "Start processing", type="primary", disabled=upload_path is None or config is None
        )

    with workspace:
        if upload_path is not None and config is not None:
            render_input_section(upload_path, config.settings)
        st.markdown("**Processed video**")
        progress_area = st.container()
        if start_clicked and upload_path is not None and config is not None:
            run_processing(upload_path, uploaded.name, config, progress_area)
        with progress_area:
            render_processed_video(st.session_state.get("bundle"))

    bundle = st.session_state.get("bundle")
    if bundle is not None:
        st.divider()
        render_analytics(bundle)


main()
