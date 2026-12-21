# Open-Vocabulary Video Analytics

Generic real-time video analytics web app. It processes a **video file** or a **webcam** with open-vocabulary models from [Ultralytics](https://docs.ultralytics.com) (YOLOE-26, YOLO-World v2 or SAM 3.1), draws the detected classes and shows a red **ALARM** banner when a logical condition over those classes is met.

- Text-prompted classes, each with its own box color: no training, just describe what to detect.
- Configurable project name, shown in the top bar and the browser tab.
- Alarm conditions with `and`, `or`, `not` and parentheses.
- Live camera preview and an in-page player for the selected video before processing.
- A gallery of sample videos (`sample_videos/` folder) to pick inputs from.
- Live view of the processed video with FPS, progress and ETA for video files, downloadable result.
- CPU or GPU, with automatic fallback to CPU.
- Optional batch mode (developer tool) to process every video of a folder.

### Example use case: Spills & Falls

The app ships configured for this example: it marks `standing person` (green), `fallen person` (red) and `liquid spill` (blue), and raises the alarm on `fallen person or liquid spill`.

To use it for something else, open **Settings** and change the project name, the classes and the alarm. For example, *PPE Compliance* with `person with helmet`, `person without helmet` and alarm `person without helmet`. No code changes are needed.

## Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Git (needed to install the CLIP package from GitHub)

## Installation

```bash
uv venv .venv
# Windows: .venv\Scripts\activate    |    Linux/macOS: source .venv/bin/activate
uv pip install -r requirements.txt
```

### GPU (optional)

On Windows, a plain install gets a **CPU-only** PyTorch. To use an NVIDIA GPU, install the CUDA build first (pick the command for your CUDA version at [pytorch.org](https://pytorch.org/get-started/locally/)), then the requirements:

```bash
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
```

Check it with `python -c "import torch; print(torch.cuda.is_available())"`.

### SAM 3.1 weights (optional, manual)

SAM 3.1 weights are gated and are not downloaded automatically:

1. Request access at <https://huggingface.co/facebook/sam3.1>.
2. Once approved, download `sam3.1_multiplex.pt`.
3. Put it in the `models/` folder (created on the first run).

Until then, SAM 3.1 appears disabled in Settings.

## Run

```bash
python app.py
```

Open <http://127.0.0.1:5000>.

## Usage

**Run tab:** choose `Video file` (pick or drop a file), `Sample videos` (pick one from the gallery) or `Camera`. The selected video plays in the viewer and the camera shows its live feed. Click **Process** to watch the processed result live (with FPS), **Stop** at any time, and **Download** the processed video when it ends.

![Run tab](docs/media/run_ui_example.png)

Processed frame:

![Detection example](docs/media/detection_example.png)

**Settings tab:** project name, model, variant, device, confidence threshold, overlap (IoU) threshold, image size, classes and colors, and the alarm condition. Class order is priority: when boxes of different classes overlap above the IoU threshold, only the class higher in the list is kept (drag to reorder). **Enable batch mode** (off by default) adds a `Folder (batch)` source: **Choose folder…** opens the system folder dialog and every video in that folder (first level) is processed with the current settings and saved to `outputs/`. Click **Save**. Settings are locked while processing and apply to the next run.

![Settings tab](docs/media/settings_ui_example.png)

Alarm examples (a class is "true" when it is detected in the current frame):

```
fallen person or liquid spill
fallen person and not standing person
(fallen person or sitting person) and not standing person
```

Leave the alarm empty to disable it.

## Folders

| Folder | Content |
|---|---|
| `models/` | All weights and text encoders, downloaded on first use |
| `outputs/` | Processed videos: `<name>_processed_<model>_conf<NN>.mp4`, e.g. `aisle_processed_yoloe-26s_conf25.mp4` (same input, model and confidence overwrites the previous file) |
| `uploads/` | Temporary uploaded videos, deleted after each run |
| `sample_videos/` | Your sample videos (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`), shown as a gallery in the Run tab. They are never deleted |

`config.json` stores the settings and is created automatically.

## Notes and limitations

- The first run of each model downloads its weights and text encoder (YOLOE-26 encoder ≈ 240 MB), so it takes longer.
- Detection is frame by frame (no tracking). Open-vocabulary prompts such as `fallen person` or `liquid spill` may give low confidence or false detections: tune the confidence threshold, the model and the prompt wording.
- Cameras are listed as `Camera 0`, `Camera 1`… (OpenCV does not expose device names). The Camera option is hidden when no camera is found.
- The output MP4 uses the `mp4v` codec: play it with VLC or the Windows player.
- The in-page player only plays formats the browser supports (H.264 MP4, WebM). Other formats show a notice but can still be processed. Gallery thumbnails work for every format.
- Batch mode's folder dialog uses `tkinter` (included with Python on Windows and with uv). On Linux you may need `sudo apt install python3-tk`. It only works when the browser runs on the same computer as the app.
