# Setup Guide

This guide takes you from a computer with nothing installed to a running application. It assumes you know basic Python but have never installed this project. Commands are shown for Windows first, with macOS/Linux alternatives where they differ.

> **Note on testing.** The unit tests were run during development. The YOLO model, the ByteTrack integration and the Streamlit interface need packages that were not available in the development environment, so they were written carefully but **not run** there. If something fails on your machine, the troubleshooting section (step 10) covers the likely causes, and the first real run is the real test.

---

## Step 1: Install required software

### Python 3.11 or newer

1. Download Python from <https://www.python.org/downloads/> (the latest 3.11, 3.12 or 3.13 installer).
2. Run the installer. **Tick "Add python.exe to PATH"** on the first screen, then choose *Install Now*.
3. Open a new terminal (Windows: search for *PowerShell*) and verify:

```
python --version
pip --version
```

You should see `Python 3.11.x` or newer, and a pip version that mentions the same Python.

**If Python is not recognized** (`'python' is not recognized...`): the PATH option was missed. Re-run the installer, choose *Modify*, then tick *Add Python to environment variables*; or reinstall with the PATH box ticked. Close and reopen the terminal afterwards. On Windows you can also try `py --version`; if that works, use `py` instead of `python` in the commands below. On macOS/Linux use `python3` and `pip3`.

### Visual Studio Code

1. Download from <https://code.visualstudio.com/> and install it.
2. Open VS Code, click the Extensions icon (four squares) in the left bar, search for **Python** (by Microsoft) and click *Install*.

### Git (optional)

Only needed if you want to publish the project to GitHub. Download from <https://git-scm.com/downloads> and verify with `git --version`.

---

## Step 2: Create and open the project

If you received the project as a folder or zip file, unzip it somewhere simple such as `C:\Projects\smart-traffic-monitoring` and skip to "Open in VS Code".

If you are creating it yourself, make the folder and subfolders:

```
mkdir smart-traffic-monitoring
cd smart-traffic-monitoring
mkdir src, tests, data, models, outputs, .streamlit
```

(On macOS/Linux: `mkdir -p src tests data models outputs .streamlit`.) Then create each file listed in the README's folder structure and paste in its contents. Empty `.gitkeep` files go in `data`, `models` and `outputs`.

### Open in VS Code

```
code .
```

or use *File > Open Folder...* and choose the project folder. Open the integrated terminal with **Terminal > New Terminal**.

### Verify the structure

You should see exactly these files (plus the `venv` folder after step 3):

```
app.py  requirements.txt  README.md  SETUP.md  pytest.ini  .gitignore
.streamlit/config.toml
src/__init__.py  detector.py  tracker.py  vehicle_counter.py  congestion.py
    video_processor.py  analytics.py  utils.py
tests/test_vehicle_counter.py  test_congestion.py  test_analytics.py
    test_utils.py  test_video_pipeline.py
data/.gitkeep  models/.gitkeep  outputs/.gitkeep
```

---

## Step 3: Create a virtual environment

A **virtual environment** is a private folder of Python packages for this project only. It keeps this project's libraries (some are large) separate from other projects and from your system Python, so versions do not clash and you can delete the folder to uninstall everything.

Run the commands for your shell from inside the project folder.

**Windows PowerShell**

```
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows Command Prompt**

```
python -m venv venv
venv\Scripts\activate.bat
```

**macOS / Linux**

```
python3 -m venv venv
source venv/bin/activate
```

**Verify activation:** the prompt starts with `(venv)`. You can also run `where python` (Windows) or `which python` (macOS/Linux); the path should point inside the `venv` folder.

**Activation problems**

- *PowerShell: "running scripts is disabled on this system"* - run this once, then activate again:
  `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`
  Or simply use Command Prompt instead.
- *`python -m venv` fails on Linux* - install the venv package, e.g. `sudo apt install python3-venv`.
- *Activated but `(venv)` is missing* - you are probably in a different terminal window; activate it in the one you are using.

---

## Step 4: Install project dependencies

With the environment active:

```
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` lists every package the project needs, with minimum versions. `pip install -r` reads it and installs them all. The download is large (PyTorch comes in with Ultralytics; expect several hundred MB to a few GB of disk and several minutes).

**Common installation errors**

- *"No matching distribution found" for torch or another package* - your Python version may be too new for the available wheels. Install Python 3.11 or 3.12 and recreate the virtual environment.
- *Timeouts or SSL errors* - check your connection or proxy, then re-run the command; pip resumes with cached downloads.
- *"Microsoft Visual C++ 14.0 or greater is required"* - a package is trying to compile from source. Upgrade pip (first command above) and make sure you are on a supported Python version; otherwise install the "Microsoft C++ Build Tools".
- *"No space left on device" / `OSError: [Errno 28]`* - free up disk space; the install needs a few GB.
- *Version conflict messages* - delete the `venv` folder, recreate it (step 3) and install again into a clean environment.

Check that the main imports work:

```
python -c "import cv2, numpy, pandas, plotly, streamlit, ultralytics; print('imports OK')"
```

---

## Step 5: Configure YOLO model weights

- **Model used:** YOLOv8 nano (`yolov8n.pt`, the default, fastest on CPU) or YOLOv8 small (`yolov8s.pt`, slower, usually more accurate). Choose in the interface.
- **Source:** these are official pretrained weights published by Ultralytics, trained on the COCO dataset (80 everyday object classes). This project does **not** train a model; it only uses these weights and keeps the classes car, motorcycle, bus and truck.
- **Licence:** Ultralytics code and weights are under AGPL-3.0, with a commercial licence also offered. Read the current terms at <https://www.ultralytics.com/license> before publishing or deploying. The weights are excluded from Git by `.gitignore`.
- **Download:** automatic. The first time you start processing, Ultralytics downloads the file to `models/yolov8n.pt` (needs internet once; a few MB for nano). The app then loads it from that folder.
- **Manual download (if automatic download fails):** get `yolov8n.pt` from the Ultralytics assets releases at <https://github.com/ultralytics/assets/releases> and place it in the `models` folder.
- **Check that loading works:**

```
python -c "from src.detector import VehicleDetector; VehicleDetector('yolov8n.pt'); print('model OK')"
```

If this prints `model OK`, detection is ready.

---

## Step 6: Prepare traffic videos

- **Supported formats:** `.mp4`, `.avi`, `.mov`, `.mkv` (up to 500 MB). MP4 with H.264 is the safest choice.
- **Where to get footage:**
  - Record your own, e.g. from a window or bridge looking at a road (do not film where recording is not allowed).
  - Free stock video sites such as Pexels or Pixabay; read each video's licence first.
  - Research datasets (for example UA-DETRAC or MOT challenge sequences) - check their terms, many are non-commercial only.
- **Good footage:** a fixed camera, vehicles moving across the frame (not directly towards the camera), daylight, reasonable resolution. Start with a 10-30 second clip; CPU processing is slow.
- **Do not commit video files** or distribute other people's footage without permission. `.gitignore` excludes videos.
- **Uploaded video:** use the file uploader in the app. A copy is saved in `data/uploads/` and replaced when you upload a new file.
- **Webcam:** not implemented in this version.
- **Where files go:**

```
smart-traffic-monitoring/
├── data/uploads/      copy of the video you uploaded
├── models/            yolov8n.pt (downloaded automatically)
└── outputs/           processed_<name>_<timestamp>.mp4
```

You can delete files in `data/uploads` and `outputs` at any time.

---

## Step 7: Run the project

```
streamlit run app.py
```

This starts a small local web server that runs `app.py` and serves the interface. Streamlit prints something like:

```
Local URL: http://localhost:8501
```

Your browser normally opens automatically. If not, copy that address into your browser. Stop the server with `Ctrl+C` in the terminal.

---

## Step 8: Use the application

1. **Open the application** in your browser.
2. **Upload a traffic video** with the uploader. A preview and the first frame appear.
3. **Adjust confidence settings.** Lower the confidence threshold to detect more vehicles (and more false ones); raise it for fewer. Start at 0.35.
4. **Set the counting line and road region** with the sliders; the preview frame shows where they are. Put the line where vehicles cross it cleanly, and the road region over the lanes you care about.
5. **Start processing.** For a first test, set "Process only the first N seconds" to 20. A progress bar and live frames appear.
6. **View vehicle detection.** In the processed video each vehicle has a box with class and confidence.
7. **Check vehicle tracking IDs.** Each label contains `#<id>`. The ID should stay the same as the vehicle moves.
8. **Check counting results.** The overlay shows the running total and per-class counts; the Analytics section shows the final numbers and a per-interval chart.
9. **Review congestion analysis.** The occupancy chart shows the estimated road occupancy with the Moderate and High thresholds; the table shows how much of the video fell at each level. Adjust the thresholds in "Congestion thresholds" to suit your camera and re-run.
10. **Download the processed video** with the button under the video, and **export statistics** with the two CSV buttons under the charts.

Processing speed (FPS) is measured for the whole pipeline on your machine and shown after each run.

---

## Step 9: Run tests

```
pytest tests/ -v
```

Each line shows a test name and `PASSED` or `FAILED`. A summary such as `92 passed` at the end means everything is fine. For a failure, pytest prints the assertion that failed and the values involved; read the first error message. The tests use small synthetic data, need no internet and do not need the YOLO weights.

---

## Step 10: Troubleshooting

| Problem | Likely cause | Solution |
|---|---|---|
| Python not recognized | Python not on PATH | Reinstall with "Add python.exe to PATH", or use `py` (Windows) / `python3` (macOS/Linux). Reopen the terminal. |
| pip installation fails | Old pip, unsupported Python version, network issue, low disk space | `python -m pip install --upgrade pip`; use Python 3.11 or 3.12; check connection and free disk space. |
| Virtual environment will not activate | PowerShell script policy, wrong command for your shell | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` or use Command Prompt; check the activation command for your shell in step 3. |
| `ModuleNotFoundError: No module named ...` | Environment not active, or packages not installed | Activate `venv` (the prompt shows `(venv)`), then `pip install -r requirements.txt`. In VS Code choose the interpreter: *Ctrl+Shift+P > Python: Select Interpreter > venv*. |
| YOLO model loading error | No internet for the first download, corrupted download, wrong folder | Check the connection, delete `models/yolov8n.pt` and retry, or download it manually into `models/` (step 5). Run the check command in step 5 to see the full error. |
| OpenCV cannot open or read the video | Unsupported codec, corrupted file | Convert to H.264 MP4 (for example with HandBrake or `ffmpeg -i in.mov -c:v libx264 out.mp4`). Try a different file to confirm the install is fine. |
| `streamlit` is not recognized | Environment not active, or install failed | Activate `venv`; or run `python -m streamlit run app.py`. |
| Webcam permission issues | Not applicable | Webcam input is not implemented in this version. |
| Processing is slow on CPU | Large frames, big model, long video | Use `yolov8n`, set inference size to 320 or 480, maximum frame width 640, and process only the first N seconds. CPU processing is usually slower than real time. |
| Out of memory | Large frames, many other programs open | Lower the frame width and inference size, close other applications, process a shorter clip. Frames are processed one at a time, so memory use does not grow with video length. |
| Video codec errors / processed video does not play in the browser | OpenCV cannot write H.264 itself; the bundled ffmpeg step failed or was skipped | The app re-encodes with the `imageio-ffmpeg` package. Confirm it is installed (`pip install imageio-ffmpeg`). If it still fails, use the download button and open the file in VLC or another desktop player. |
| Uploaded file rejected | Unsupported extension, empty or over 500 MB | Use MP4/AVI/MOV/MKV under 500 MB. |
| Port already in use | Another Streamlit instance is running | Close it, or run `streamlit run app.py --server.port 8502`. |

---

## Step 11: Run the application in future sessions

1. Open the project folder in VS Code (*File > Open Folder...*).
2. Open the terminal (**Terminal > New Terminal**).
3. Activate the virtual environment:

   Windows PowerShell: `.\venv\Scripts\Activate.ps1`
   Windows Command Prompt: `venv\Scripts\activate.bat`
   macOS/Linux: `source venv/bin/activate`

4. Start the app:

```
streamlit run app.py
```

You do not need to reinstall anything; the packages and downloaded model stay in place.
