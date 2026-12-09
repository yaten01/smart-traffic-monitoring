# Smart Traffic Monitoring and Congestion Analysis System

A small computer vision application that analyses traffic videos: it detects vehicles with a pretrained YOLO model, tracks them with ByteTrack, counts them as they cross a virtual line, estimates how crowded the road region is, and shows the results in a Streamlit interface.

It was written as a portfolio project to practise video processing, object tracking, simple analytics and structuring a Python application into testable modules.

## Problem statement

Counting vehicles and judging how busy a road is usually means watching footage by hand. This project automates a basic version of that for recorded video: how many vehicles of each type passed a line, and how crowded a chosen part of the road looked over time.

## Main features

- Vehicle detection (car, motorcycle, bus, truck) with a COCO-pretrained YOLOv8 model; adjustable confidence threshold and class selection.
- Multi-object tracking with ByteTrack so each vehicle keeps an ID across frames, and briefly hidden vehicles can recover it.
- Line-crossing counting: each tracked vehicle is counted at most once, per class, with an optional direction filter.
- Congestion estimate (Low / Moderate / High) from the number of vehicles in a road region and the share of the region covered by vehicle boxes. Thresholds are configurable.
- Statistics computed from the processed video: counts per time interval, density over time, share of time at each congestion level, processing FPS.
- Annotated output video (boxes, class, ID, confidence, counting line, running counts) and CSV export.

## Technology stack

| Technology | Purpose |
|---|---|
| Python 3.11+ | Language |
| OpenCV | Reading, resizing, drawing and writing video |
| Ultralytics YOLO (YOLOv8) | Pretrained object detection |
| ByteTrack (Ultralytics implementation) | Tracking |
| Streamlit | User interface |
| Pandas, NumPy | Data handling |
| Plotly | Charts |
| imageio-ffmpeg | Bundled ffmpeg used to re-encode output to H.264 so browsers can play it |
| Pytest | Unit tests |

## Architecture

```
video file
   |
   v
OpenCV frame reader --> resize (keeps aspect ratio)
   |
   v
VehicleDetector (YOLO) --> detections
   |
   v
VehicleTracker (ByteTrack) --> tracks with IDs
   |            |
   |            +--> VehicleCounter: line crossings, per-class counts
   |            +--> congestion: vehicles in region + occupancy -> level
   v
draw boxes / IDs / line / counts --> VideoWriter --> ffmpeg re-encode (H.264)
                                          |
                                          v
                               analytics: DataFrames, interval tables, CSV
```

`video_processor.process_video` receives the detector and tracker as parameters. The unit tests use this to run the whole pipeline with a simple stand-in detector and tracker, without Ultralytics installed.

## Folder structure

```
smart-traffic-monitoring/
├── app.py                  Streamlit interface
├── requirements.txt
├── README.md
├── SETUP.md                Step-by-step installation and usage guide
├── pytest.ini              Lets pytest import the src package
├── .gitignore
├── .streamlit/config.toml  Light theme, accent colour, upload size limit
├── src/
│   ├── __init__.py
│   ├── detector.py         YOLO loading and vehicle detection
│   ├── tracker.py          ByteTrack wrapper
│   ├── vehicle_counter.py  Line-crossing logic and per-class counts
│   ├── congestion.py       Road region, density measures, congestion levels
│   ├── video_processor.py  Frame loop, drawing, output video, FPS
│   ├── analytics.py        Statistics, interval tables, CSV export
│   └── utils.py            Constants, errors, file validation, video helpers
├── tests/
│   ├── test_vehicle_counter.py
│   ├── test_congestion.py
│   ├── test_analytics.py
│   ├── test_utils.py
│   └── test_video_pipeline.py   Pipeline test on a synthetic video
├── data/                   Uploaded videos are saved in data/uploads (git-ignored)
├── models/                 YOLO weights are stored here (git-ignored)
└── outputs/                Processed videos (git-ignored)
```

## Installation summary

```bash
python -m venv venv
# Windows PowerShell:  .\venv\Scripts\Activate.ps1
# macOS / Linux:       source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The full beginner guide, including Windows specifics and troubleshooting, is in [SETUP.md](SETUP.md).

## Running

```bash
streamlit run app.py
```

Open the address Streamlit prints (usually http://localhost:8501), upload a video, adjust the settings and press **Start processing**. On the first run the YOLO weights are downloaded into `models/`, so an internet connection is needed once.

Run the tests with:

```bash
pytest tests/ -v
```

## Screenshots

No screenshots are included yet. After running the app on your own video you can add them to a `docs/` folder and reference them here.

## Sample output

For each processed video the application produces:

- an annotated MP4 (bounding boxes with class, track ID and confidence; the counting line; the road region outline; running counts and congestion level),
- a statistics CSV with one row per time interval (counts by class, mean vehicles in the road region, mean occupancy, dominant congestion level),
- a crossing-events CSV (frame, time, track ID, class, direction),
- charts of vehicles counted per interval and estimated road occupancy over time.

All values come from the processed video; nothing is pre-filled.

## Model and licensing

Detection uses YOLOv8 weights (`yolov8n.pt` or `yolov8s.pt`) published by Ultralytics, pretrained on the COCO dataset. They are **not** trained by this project. Ultralytics code and weights are released under AGPL-3.0 (with a separate commercial licence available); check the current terms at <https://www.ultralytics.com/license> before publishing or distributing anything built on them. The weights are not committed to this repository. Choose a licence for your own code accordingly.

## Limitations

- The congestion level is a simple heuristic based on one camera view. It is not a validated traffic measurement, and the default thresholds were not calibrated against real data. Adjust them for your camera angle and road.
- Counting accuracy has not been measured. It depends on camera angle, occlusion, lighting, video resolution and the chosen confidence threshold.
- The counting line is horizontal and the road region is a full-width band, both set with sliders. Roads that are not roughly horizontal in the image, or that need an irregular region, are not supported by the interface (the counter itself accepts arbitrary lines).
- ByteTrack only receives detections above the confidence threshold, so the low-confidence recovery step of the original algorithm has limited effect.
- Vehicle class can occasionally flip between frames; a vehicle is counted under the class it has when it crosses the line.
- Occupancy sums bounding-box areas, so overlapping boxes are counted twice.
- Processing is not real time on a typical CPU, and no real-time performance is claimed. Check the FPS shown after a run.
- Webcam input is not implemented.
- Videos are processed offline from a file; there is no streaming input.

## Future improvements

- Webcam or RTSP stream input.
- Draw the counting line and road polygon directly on a frame.
- Feed low-confidence detections to ByteTrack for better recovery.
- Evaluate counting accuracy against manually counted ground truth and report it.
- Speed estimation with a calibrated camera view.
- Optional GPU use and batch processing of several videos.
