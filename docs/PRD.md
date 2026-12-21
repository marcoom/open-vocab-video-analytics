# PRD — Open-Vocabulary Video Analytics

*Example use case shipped as the default configuration: **Spills & Falls**.*

| Field | Value |
|---|---|
| Version | 1.6 (batch mode for folders, output names with model and confidence) |
| Date | 2026-12-15 |
| Status | Ready for implementation |
| Language of the app UI | English |

---

## 1. Overview

**Open-Vocabulary Video Analytics** is a generic, local web application for real-time video analytics. It takes a **video file** (uploaded or picked from a **sample videos gallery**) or a **webcam** as input, previews it in the page (video player or live camera feed), runs **open-vocabulary object detection** frame by frame using models from the **Ultralytics** package (YOLOE-26, YOLO-Worldv2 or SAM 3.1), draws the detections, raises a visual **alarm** when a user-defined logical condition over the detected classes is met, and lets the user **download the processed video**.

The application is **not tied to a single use case**: what it detects, which situations raise the alarm and even the **project name** shown in the UI are configured from Settings. It ships pre-configured with an **example use case, "Spills & Falls"**: detecting **fallen people** and **liquid spills** (raising an alarm) versus **standing people** (no alarm). Any other set of text-prompted classes can be configured (e.g. PPE compliance, intrusion, vehicles), turning the same app into a different product without code changes.

### 1.1 Goals

- Ready to use: open the app, pick a source (seeing it before processing), click **Process**, watch with live FPS, download.
- Generic and reusable: the use case is pure configuration (project name, classes, colors, alarm); no use-case-specific code.
- Fully configurable from a separate **Settings** section: project name, model, variant, device, confidence, image size, classes and colors, alarm condition.
- Clean, minimal, pleasant UI.
- **Minimal code**: as few lines and files as possible, readable, maintainable, following good practices, without over-engineering.
- **Minimal dependencies**: Flask + Ultralytics (+ the Ultralytics CLIP fork required by its text encoders).

### 1.2 Non-goals (v1)

- Object tracking (detection is strictly frame by frame).
- Temporal filtering of alarms (no "N consecutive frames" logic).
- Alarm event log, snapshots or notifications.
- Count-based alarm conditions (e.g. `standing person >= 3`).
- RTSP / IP cameras or any source other than a video file (uploaded or from `sample_videos/`) or a local webcam.
- Docker image / Dockerfile.
- Multi-user support, authentication, concurrent jobs.
- Drawing segmentation masks (boxes only, for every model).
- CPU performance warnings in the UI.

---

## 2. Users and usage context

- A single operator running the app locally on their own machine (Windows laptop/desktop is the primary target; Linux/macOS should also work).
- The app is served on `http://127.0.0.1:5000` and used from a browser on the same machine.
- One processing job at a time.

---

## 3. Technical stack and constraints

| Item | Decision |
|---|---|
| Language | Python **3.11+** (required for `contextlib.chdir`) |
| Environment | **uv** virtual environment in `.venv` |
| Web framework | **Flask** (single `app.py`) |
| CV / inference | **Ultralytics >= 8.4.0** (required by YOLOE-26), OpenCV (installed as an Ultralytics dependency, `opencv-python`) |
| Text encoder dependency | Ultralytics CLIP fork, pinned in `requirements.txt` (avoids a runtime `pip install` on first `set_classes()`) |
| Frontend | Plain **HTML + CSS + JavaScript**, one file each. No frameworks, no CDNs, no build step |
| Video streaming | **MJPEG** (`multipart/x-mixed-replace`) from Flask, shown in an `<img>` |
| Persistence | `config.json` in the project root, created automatically with defaults |
| Prerequisites | Python 3.11+, uv, **Git** (needed to install the CLIP fork from GitHub) |

### 3.1 Code quality rules

- Simplicity first: no classes unless they clearly reduce code; small, well-named functions; no premature abstractions.
- Constants at the top of `app.py` (paths, model catalog, defaults).
- All filesystem paths absolute, built from `BASE_DIR = Path(__file__).parent`.
- No `eval` of user input without the AST whitelist described in §8.
- Type hints on public functions, short docstrings only where intent is not obvious.
- No comments that repeat the code.

### 3.2 Line budgets (maximums, excluding blank lines)

| File | Max lines |
|---|---|
| `app.py` | 470 |
| `templates/index.html` | 145 |
| `static/app.js` | 410 |
| `static/style.css` | 130 |

These are ceilings, not targets: less is better as long as readability is kept.

---

## 4. Project structure

```
<project-folder>/
├── app.py                  # Flask app: routes, config, inference worker, alarm evaluator
├── templates/
│   └── index.html          # Single page: Run + Settings tabs
├── static/
│   ├── style.css
│   └── app.js
├── requirements.txt
├── README.md
├── docs/
│   └── PRD.md              # this document (the only copy)
├── .gitignore              # .venv/, models/, outputs/, uploads/, config.json, __pycache__/
├── config.json             # auto-created at first run (git-ignored)
├── models/                 # auto-created; ALL weights and text encoders live here (git-ignored)
├── outputs/                # auto-created; processed videos accumulate here (git-ignored)
├── uploads/                # auto-created; temporary uploaded videos (git-ignored)
└── sample_videos/          # auto-created; user's sample videos shown as a gallery (tracked, never deleted)
```

`models/`, `outputs/`, `uploads/` and `sample_videos/` are created at startup with `mkdir(exist_ok=True)`. Nothing is downloaded into the project root.

---

## 5. Models

### 5.1 Catalog

| Family (UI label) | Variants (UI label → weight file) | Download | Text encoder |
|---|---|---|---|
| **YOLOE-26** | Nano → `yoloe-26n-seg.pt`, Small → `yoloe-26s-seg.pt`, Medium → `yoloe-26m-seg.pt`, Large → `yoloe-26l-seg.pt`, XLarge → `yoloe-26x-seg.pt` | Automatic on first use | `mobileclip2_b.ts` (~254 MB), automatic on first `set_classes()` |
| **YOLO-World v2** | Small → `yolov8s-worldv2.pt`, Medium → `yolov8m-worldv2.pt`, Large → `yolov8l-worldv2.pt`, XLarge → `yolov8x-worldv2.pt` | Automatic on first use | CLIP ViT-B/32, automatic on first `set_classes()` |
| **SAM 3.1** | *(no variants — selector disabled)* → `sam3.1_multiplex.pt` | **Manual** (gated on Hugging Face) | Built in |

- Prompt-free YOLOE checkpoints (`*-seg-pf.pt`) are **excluded**: they do not accept `set_classes()`.
- YOLOE-11 / YOLOE-v8 and YOLO-World v1 are **excluded**.
- **Default model:** YOLOE-26, Small (`yoloe-26s-seg.pt`).
- **Variants are always listed from smallest to largest** (Nano → XLarge). The catalog dict is defined in that order and Flask must not sort JSON keys (`app.json.sort_keys = False`), so the order reaches the UI unchanged.

The catalog is a single dict constant in `app.py`, also sent to the frontend so the UI never hard-codes model names:

```python
MODELS = {
    "yoloe":  {"label": "YOLOE-26", "variants": {"n": "yoloe-26n-seg.pt", "s": "yoloe-26s-seg.pt", "m": "yoloe-26m-seg.pt", "l": "yoloe-26l-seg.pt", "x": "yoloe-26x-seg.pt"}},
    "world":  {"label": "YOLO-World v2", "variants": {"s": "yolov8s-worldv2.pt", "m": "yolov8m-worldv2.pt", "l": "yolov8l-worldv2.pt", "x": "yolov8x-worldv2.pt"}},
    "sam":    {"label": "SAM 3.1", "variants": {"default": "sam3.1_multiplex.pt"}},
}
```

### 5.2 Weights location (`models/`)

- Ultralytics downloads a weight to the path it is given, but text encoders (MobileCLIP) are downloaded to the **current working directory** on the first `set_classes()` call.
- Therefore **model loading and `set_classes()` run inside `with contextlib.chdir(MODELS_DIR):`**, passing bare file names. Every weight and encoder ends up in `models/`.
- This is safe because: (a) it only happens at the start of a job, (b) only one job runs at a time, (c) every other path in the app is absolute.
- Verified during implementation: the YOLO-World CLIP encoder is stored by Ultralytics under `<weights_dir>/clip`, which resolves to `models/weights/clip/` because of the `chdir`. Everything stays inside `models/`.

### 5.3 SAM 3.1 availability

- SAM 3.1 is **available only if `models/sam3.1_multiplex.pt` exists** (checked each time the frontend requests the app state).
- If missing, the **SAM 3.1 option is shown but disabled** in the model selector, with the hover text: **`Weights not found in models/`**.
- If `config.json` says `sam` but the file is missing at start time, the job fails with a clear error (see §12).

### 5.4 Loading and inference per family

All families must produce the same output: a list of `(x1, y1, x2, y2, class_index, confidence)` taken from the Ultralytics `Results.boxes` (`xyxy`, `cls`, `conf`). Masks are ignored.

```python
# YOLOE-26
with contextlib.chdir(MODELS_DIR):
    model = YOLOE(weight); model.set_classes(names)
boxes = model.predict(frame, conf=conf, imgsz=imgsz, device=device, verbose=False)[0].boxes

# YOLO-World v2
with contextlib.chdir(MODELS_DIR):
    model = YOLOWorld(weight); model.set_classes(names)
boxes = model.predict(frame, conf=conf, imgsz=imgsz, device=device, verbose=False)[0].boxes

# SAM 3.1 (text prompts)
from ultralytics.models.sam import SAM3SemanticPredictor
with contextlib.chdir(MODELS_DIR):
    predictor = SAM3SemanticPredictor(overrides=dict(model=weight, task="segment", mode="predict",
                                      conf=conf, device=device, half=(device != "cpu"), save=False, verbose=False))
predictor.set_image(frame)
boxes = predictor(text=names)[0].boxes
```

- Model objects are created **once per job** (not per frame).
- `imgsz` applies to YOLOE and YOLO-World only. SAM 3.1 uses its native input resolution, so the **Image size control is disabled when SAM 3.1 is selected** (same as the variant selector).
- Implementation must verify that SAM 3.1 class indices map to the order of `names` (expected behavior); if not, map via `results.names`.

### 5.5 Device selection

- Options in Settings: **CPU** and **GPU**.
- At job start: `device = "0" if config.device == "gpu" and torch.cuda.is_available() else "cpu"`.
- If GPU was selected but CUDA is not available, the job runs on CPU and the UI shows a notice: **`GPU not available — running on CPU`**:
  - In Settings, next to the device selector (permanent while CUDA is unavailable and GPU is selected).
  - On the Run tab, in the status line while processing.
- `torch.cuda.is_available()` is reported by `GET /api/state` (`cuda: true|false`).

---

## 6. Video sources

### 6.1 Video file

- Uploaded from the browser (file picker + drag & drop) as `multipart/form-data` when **Process** is clicked.
- Accepted extensions: `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm` (`accept` attribute on the input; server rejects others with 400).
- No size limit (local tool).
- Saved to `uploads/` and **deleted when the job ends** (finished, stopped or error).
- If OpenCV cannot open it or it has 0 frames → error `Could not open video file`.

### 6.2 Webcam

- Opened by OpenCV in the backend; frames are shown **inside the web page** via the MJPEG stream. **No OpenCV window is ever opened** (`cv2.imshow` is not used).
- **Discovery:** `GET /api/cameras` probes indices `0..4` with `cv2.VideoCapture(i, backend)` where `backend = cv2.CAP_DSHOW` on Windows (much faster opening) and `cv2.CAP_ANY` elsewhere. A camera is listed if it opens and `read()` returns a frame. Each probe is released immediately.
- Listed as **`Camera 0`**, **`Camera 1`**, … (OpenCV exposes no device names).
- Discovery runs when the page loads, and a small **refresh** icon button next to the camera dropdown re-runs it. Discovery is skipped (returns the last list) while a job is running, since the camera may be in use.
- **If no camera is found, the `Camera` source option is not shown** — only `Video file` is available.
- A webcam job runs until the user clicks **Stop**.
- **Live preview:** when `Camera` is selected (and before processing), the viewer shows the raw camera feed via `GET /preview/<index>` (MJPEG, no inference, nothing recorded). Selecting another camera switches the preview.
- **Exclusive camera access:** a camera can only be opened once (DirectShow on Windows), so a `camera_lock` guards it:
  - Only the newest preview stream runs (a global preview counter; older streams stop at their next frame).
  - A preview stops by itself as soon as a job starts (`loading`), and the job acquires `camera_lock` (5 s timeout) before opening the camera, so the preview has released it.
  - Camera discovery stops the preview and takes the lock while probing; the frontend reconnects the preview afterwards.

### 6.3 Sample videos

- Folder `sample_videos/` in the project root (created at startup, tracked in the repo, files are never modified or deleted by the app).
- `GET /api/samples` lists the files with an accepted extension (§6.1), sorted by name. If there are none, the `Sample videos` source option is hidden.
- The Run tab shows them as a **gallery** of cards (thumbnail + file name). Clicking a card selects it as the input.
- Thumbnails are generated by OpenCV on the server (`GET /thumb/<name>`: frame at 10% of the video, 320 px wide JPEG), so they work for every format, including those the browser cannot play.
- Processing a sample (`source=sample`, `name=<file>`) reads the file in place, without copying it. The name is reduced to its base name (`Path(name).name`), so path traversal is impossible.
- Output naming is the same as for uploads (§9.4).

### 6.5 Batch mode (developer tool)

A way to process **every video of a folder** in one go, meant for development and evaluation; the default UI stays a simple demo.

- **Off by default.** Enabled only from Settings (General card, *Developer tools*: checkbox **Enable batch mode**, with an ⓘ tooltip). Stored in `config.json` as `"batch": false`.
- When enabled (and saved), the Run tab shows one more source: **`Folder (batch)`**. When disabled, the option is hidden and the selection falls back to `Video file`. The server also rejects batch jobs while it is disabled.
- **Choosing the folder:** a **Choose folder…** button. The server opens the **native OS folder dialog** with `tkinter.filedialog.askdirectory` (standard library, no dependency) on the same machine, forced in front of the browser (`-topmost`), and returns the real path plus the list of videos (`POST /api/pick-folder`). No file is uploaded or copied. While the dialog is open the button reads *Waiting for dialog…*; only one dialog can be open at a time (`409` otherwise).
  - Chosen because the app runs locally: the browser alternative (`<input webkitdirectory>`) cannot give a path, so every video would have to be uploaded and copied, with a browser confirmation each time.
  - Limitation: it only works when the browser runs on the same machine as the server, and it needs `tkinter` (bundled with the Windows and uv Python builds; on Linux `sudo apt install python3-tk`). Without it the endpoint returns a clear error and the rest of the app is unaffected.
- Next to the button: `12 videos found · C:\videos\tests` (or `No videos found`); hovering shows the file names. **Process** is enabled only if at least one video was found.
- **Videos considered:** files with an accepted extension (§6.1) in the **first level** of the folder only (no recursion), sorted by name. Files are read in place and never modified or deleted.
- **Processing:** with the current settings, the model is loaded **once** and the videos are processed **sequentially**, each saved to `outputs/` with the standard name (§9.4).
- **Progress:** the viewer shows the live processed stream of the current video; the status line reads `Video 3 of 12 · aisle.mp4 · Processing on CPU · 4.2 FPS`; the progress bar and ETA cover the **whole batch** (frames done over the total frames of every video).
- **Errors:** a video that cannot be opened is skipped and the batch goes on; the final status lists them (`Finished · 11 videos saved to outputs/ · 1 failed: broken.mp4`).
- **Stop** ends the whole batch; the video being processed is saved up to that point (`Stopped · 3 videos saved to outputs/`).
- **Download** is disabled for batch jobs: results are already in `outputs/`.

### 6.4 Viewer before processing

The viewer always shows something meaningful for the current selection:

| Selection | Viewer shows |
|---|---|
| Nothing selected | Placeholder `Select a source and click Process` |
| Video file (uploaded) | HTML5 `<video controls>` player with the local file (`URL.createObjectURL`, no upload until Process) |
| Sample video | HTML5 player with `/samples/<name>` (served with HTTP range support so seeking works) |
| Camera | Live raw feed (§6.2) |
| Job loading / running / just finished | Processed MJPEG stream (the player is paused and hidden). The last processed frame stays visible until the user changes the selection |

- If the browser cannot play the selected format (e.g. `mp4v`, AVI, MKV), the viewer shows: `This format can't be played in the browser, but it can be processed.` Processing is not affected.

---

## 7. Configuration

### 7.1 `config.json` schema and defaults

Created with these defaults if missing; if unreadable/invalid it is overwritten with defaults (log a warning).

```json
{
  "title": "Spills & Falls",
  "model": "yoloe",
  "variant": "s",
  "device": "cpu",
  "conf": 0.25,
  "iou": 0.7,
  "batch": false,
  "imgsz": 640,
  "classes": [
    {"name": "standing person", "color": "#22c55e"},
    {"name": "fallen person",   "color": "#ef4444"},
    {"name": "liquid spill",    "color": "#3b82f6"}
  ],
  "alarm": "fallen person or liquid spill"
}
```

### 7.2 Validation rules (server side, on `POST /api/config`)

| Field | Rule |
|---|---|
| `title` | Project name: whitespace collapsed, 1–40 chars. **Optional when reading** an existing `config.json` (missing → `Spills & Falls`), so older config files keep their settings |
| `model` | One of `MODELS` keys; `sam` only if weights exist |
| `variant` | Key of the chosen model's `variants` (for `sam`: `default`) |
| `device` | `cpu` or `gpu` |
| `conf` | Float in `[0.05, 0.95]` |
| `iou` | Overlap (IoU) threshold, float in `[0, 1]`. **Optional when reading** an existing `config.json` (missing → `0.7`) |
| `batch` | Boolean (JSON `true`/`false` only). **Optional when reading** (missing → `false`) |
| `imgsz` | One of `320, 480, 640, 960, 1280` |
| `classes` | 1 to 20 items; `name` trimmed, non-empty, ≤ 40 chars, unique (case-insensitive), must **not** contain `(`, `)` or the whole words `and`, `or`, `not`; `color` matches `#RRGGBB` |
| `alarm` | Empty string (= alarm disabled) or a valid expression per §8 that references only configured classes |

On failure, return `400 {"error": "<human-readable message>"}`; the UI shows it next to the offending field (alarm errors under the alarm field, others as a toast). Nothing is saved on failure.

Config changes are **rejected with 409 while a job is running**, and the Settings form is disabled in the UI during processing. Saved changes apply to the **next** job.

---

## 8. Alarm condition

### 8.1 Semantics

- Each configured class name is a boolean that is **true when at least one detection of that class exists in the current frame** (detections already filtered by the confidence threshold **and by the overlap filter of §8.4**).
- Operators: `and`, `or`, `not` (case-insensitive) and parentheses `( )`. Standard precedence: `not` > `and` > `or`.
- Class names are matched case-insensitively and may contain spaces (`fallen person`).
- Empty expression → alarm never triggers.
- Evaluated **independently on every frame** (no memory between frames).

Examples: `fallen person or liquid spill` · `fallen person and not standing person` · `(fallen person or sitting person) and not standing person`.

### 8.2 Implementation (short and safe)

1. **Tokenize**: scan the lowercased expression left to right; skip spaces; emit `(` / `)`; otherwise try to match the **longest configured class name** at the current position (word-boundary aware), else match `and|or|not`; anything else → error `Unknown term near "<text>"`.
2. **Compile** once per job into a Python boolean expression string where each class becomes a placeholder `c0, c1, …` (index into `classes`) and operators/parentheses are kept.
3. **Validate** with `ast.parse(expr, mode="eval")` and walk the tree allowing only `Expression, BoolOp, And, Or, UnaryOp, Not, Name, Load`. Syntax errors → `Invalid alarm expression`.
4. **Evaluate** per frame with `eval(code, {"__builtins__": {}}, {f"c{i}": i in detected_indices ...})`.

The same function is used by `POST /api/config` validation (steps 1–3) and by the worker (step 4).

### 8.3 Alarm UX in Settings

- A single **text input** for the expression.
- An **info icon (ⓘ) with a hover tooltip**:
  > Combine class names with `and`, `or`, `not` and parentheses. Example: `fallen person or (liquid spill and not standing person)`. Leave empty to disable the alarm.
- **Clickable class chips** under the input (one per configured class, in its color). Clicking a chip inserts the class name at the cursor position, adding surrounding spaces when needed. Chips update live as classes are added, renamed or removed.
- **Validation on Save** (server side): if invalid, a red message appears directly below the input and the config is not saved.
- If a class referenced by the alarm is deleted or renamed, the expression becomes invalid and Save shows the error (the expression is not rewritten automatically).

### 8.4 Cross-class overlap filter (IoU) and class priority

**Problem.** Open-vocabulary models score every text prompt independently, so one object can be boxed several times under different classes, e.g. a fallen person detected both as `fallen person` and as `standing person` (or as `person`, which is not mutually exclusive with `fallen person`). The result is duplicated, contradictory boxes and a wrong alarm.

**Rule.** After inference and before drawing and evaluating the alarm, boxes of **different classes** whose IoU (intersection over union) is **greater than** the configured threshold are treated as **the same object**, and only one is kept:

- **The class higher in the Settings list wins** (list order = priority, top first), even if the other box has a higher confidence. The kept box keeps its own coordinates and confidence.
- Ties within the same class are ordered by confidence.
- Boxes of the **same class** are never merged here (the model's own NMS handles them).
- Threshold `1` disables the filter (IoU can never exceed 1). Threshold `0` merges any pair that overlaps at all (touching boxes, IoU = 0, are kept apart). Default `0.7`.
- Pure IoU is used (not intersection over the smaller box), so a small object inside a large one of another class (e.g. a person standing on a spill) is not merged.

**Algorithm** (greedy, a few lines, no extra dependency):

1. Sort detections by `(class index, -confidence)`.
2. Keep a detection if, for every already kept detection of another class, `IoU <= threshold`.

The alarm (§8.1) is evaluated on the kept detections only.

---

## 9. Processing pipeline

### 9.1 Worker

- One background **`threading.Thread`** per job; shared state in a module-level dict protected by a `threading.Lock`; a `threading.Event` for Stop.
- Only one job at a time: `POST /api/start` returns `409` if a job is running.

Per job:

1. Snapshot the config (immutable for the whole job).
2. Resolve device (§5.5), load the model and set classes (§5.4). Set status `loading` (UI shows "Loading model…"; the first run may download weights/encoders).
3. Open the source (§6). Read `fps` and `total_frames` (video only).
4. Loop until end of video or Stop:
   1. Read frame (BGR).
   2. Run inference → boxes, then apply the cross-class overlap filter (§8.4).
   3. Draw the kept boxes and labels (§9.2).
   4. Evaluate alarm; if true draw the banner (§9.3).
   5. Write the frame to the `cv2.VideoWriter`.
   6. JPEG-encode (`cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])`) and store as the latest frame for the stream.
   7. Update progress (frames done, alarm state) and the **processing FPS**: an exponential moving average of the instantaneous rate (`fps = 0.9·fps + 0.1·(1/Δt)`), rounded to 1 decimal. It is exposed in the status only and is **never drawn on the frame or the output video**.
5. Release capture and writer (and `camera_lock` for webcam jobs), delete the upload (only files in `uploads/`, never samples), set final status: `finished` (end of video), `stopped` (user Stop) or `error`.
6. Exceptions are caught at the job level: status `error` + message; partially written output is kept if any frames were written.

Video files are processed **as fast as the hardware allows** (not paced to the source fps).

### 9.2 Drawing detections

- Rectangle in the class color (hex → BGR), thickness `max(2, round(min(h, w) / 300))`.
- Label `"{name} {conf:.2f}"` (e.g. `fallen person 0.87`) above the box (inside it if there is no room above), on a filled background in the class color; text color white or black depending on background luminance (`0.299R + 0.587G + 0.114B > 150` → black).
- Font `cv2.FONT_HERSHEY_SIMPLEX`, scale proportional to frame size (`min(h, w) / 1000`, minimum 0.5), anti-aliased (`cv2.LINE_AA`).
- Only boxes are drawn, for all models (no masks).

### 9.3 Alarm banner

- A **solid red band across the full width at the top of the frame**, drawn over the image (the frame size does not change).
- Height: `max(40, round(0.08 * h))` px. Color: red `(0, 0, 220)` BGR.
- Text **`ALARM`**, white, bold (thickness ≥ 2), horizontally and vertically centered in the band.
- Drawn after the boxes so it is always on top. It appears both in the live view and in the saved video.
- Nothing else is shown when there is no alarm.

### 9.4 Output video

- Folder: `outputs/`. Files accumulate (never auto-deleted), but **processing the same input with the same model and confidence overwrites the previous result**, since the name has no timestamp.
- Name, the same for every mode (upload, sample, camera, batch): `<original_stem>_processed_<model>_conf<NN>.mp4`.
  - `<original_stem>`: input file name without extension, characters other than letters, digits, `_` and `-` replaced with `_`. Webcam: `camera<index>`.
  - `<model>` includes the variant, without underscores: `yoloe-26n|s|m|l|x`, `yolo-worldv2-s|m|l|x`, `sam3-1`.
  - `conf<NN>`: confidence threshold as an integer percentage (0.25 → `conf25`), avoiding a dot in the name.
  - Examples: `beverage_aisle_processed_yoloe-26s_conf25.mp4`, `camera0_processed_yolo-worldv2-l_conf10.mp4`, `hallway_processed_sam3-1_conf40.mp4`.
- Container/codec: MP4 with `cv2.VideoWriter_fourcc(*"mp4v")` (bundled with OpenCV; plays in VLC and the Windows player; in-browser playback is not required).
- Resolution: same as the source.
- FPS:
  - Video file: source fps (fallback `30` if OpenCV reports `0`).
  - Webcam: **measured processing fps**. Buffer the first 20 processed frames, compute fps from their elapsed time, then open the writer and flush the buffer. If stopped before 20 frames, use the frames collected so far.
- If Stop is pressed mid-way, the video processed so far is finalized and downloadable.

### 9.5 Progress and ETA (video files only)

- `progress = frames_done / total_frames` (clamped to 100%).
- `eta_seconds = elapsed / frames_done * (total_frames - frames_done)` (computed after ≥ 5 frames; shown as `--:--` before that).
- Shown on the Run tab as a progress bar + `42%` + `ETA 01:23` (`mm:ss`, or `h:mm:ss` if ≥ 1 h).
- Webcam jobs show no progress bar and no ETA (just a `Live` badge).

### 9.6 Processing FPS

- Shown for **both** video and webcam jobs while running, in the Run tab status line: `Processing on CPU · 14.2 FPS`.
- Not shown as an overlay and not written to the output video.

---

## 10. HTTP API

All JSON endpoints live under `/api`. Errors: `{"error": "..."}` with 400 (invalid input), 404 (not found), 409 (job running / conflict), 500 (unexpected).

| Method & path | Purpose | Request | Response |
|---|---|---|---|
| `GET /` | Serve `index.html` | — | HTML |
| `GET /api/state` | Everything the UI needs at load | — | `{config, models, sam_available, cuda, busy}` (`models` = catalog from §5.1) |
| `GET /api/cameras` | List working cameras (stops the preview while probing) | — | `{"cameras": [0, 1]}` |
| `GET /api/samples` | List sample videos | — | `{"samples": ["hallway.mp4"]}` |
| `POST /api/pick-folder` | Open the native folder dialog on the server machine (§6.5) | — | `{"folder": "C:\\videos", "videos": ["a.mp4"]}`; `folder: null` if cancelled; 409 if a dialog is already open; 500 if `tkinter` is missing |
| `GET /samples/<name>` | Serve a sample video (range requests supported) | — | Video file, 404 if missing |
| `GET /thumb/<name>` | Sample thumbnail generated with OpenCV | — | `image/jpeg`, 404 if unreadable |
| `GET /preview/<index>` | Raw live MJPEG feed of a camera (no inference) | — | `multipart/x-mixed-replace; boundary=frame` |
| `POST /api/config` | Validate + save config | Config JSON (§7.1) | Saved config, or 400/409 |
| `POST /api/start` | Start a job | `multipart/form-data`: `source=video` + `file`, `source=sample` + `name=<file>`, `source=camera` + `camera=<index>`, or `source=folder` + `folder=<path>` (batch mode must be enabled) | `{"ok": true}`, or 400/409 |
| `POST /api/stop` | Request stop | — | `{"ok": true}` (no-op if idle) |
| `GET /api/status` | Poll job state | — | See below |
| `GET /stream` | MJPEG stream of the latest processed frame | — | `multipart/x-mixed-replace; boundary=frame` |
| `GET /download/<name>` | Download an output | — | File as attachment (`send_from_directory(OUTPUTS_DIR, name, as_attachment=True)`), 404 if missing |

`GET /api/status` response:

```json
{
  "status": "idle | loading | running | finished | stopped | error",
  "source": "video | camera | batch | null",
  "progress": 0.42,
  "eta": 83,
  "alarm": true,
  "fps": 14.2,
  "device": "cpu",
  "gpu_fallback": false,
  "output": "hallway_processed_yoloe-26s_conf25.mp4",
  "error": null,
  "batch": {"index": 3, "count": 12, "name": "aisle.mp4", "saved": 2, "failed": []}
}
```

`progress`/`eta` are `null` for webcam jobs. `fps` is `null` until the first frame and after the job ends. `source` is `video` for both uploads and samples. `output` is set once the writer is opened (in a batch, the current video's output). `batch` is `null` except for batch jobs.

**Stream behavior:** the generator yields the latest JPEG whenever it changes (checked roughly every 30 ms), and ends shortly after the job reaches a final status, so the `<img>` keeps showing the last frame. The frontend (re)connects with `/stream?t=<timestamp>` on every new job to avoid caching.

The frontend polls `/api/status` every **500 ms** while a job is `loading` or `running`, and stops polling at a final status.

---

## 11. User interface

### 11.1 General

- Single page with a top bar: the **project name from the config** on the left, two tabs on the right: **Run** (default, opened first) and **Settings**.
- The project name is also the browser tab title (`<title>`). Both are rendered server-side by Jinja (`render_template("index.html", title=...)`) so there is no flash of a wrong name, and updated live by JS after saving.
- Clean, light theme: neutral background, white cards, one accent color, system font stack, generous spacing, rounded corners, subtle shadows. CSS variables for colors/spacing. Responsive down to ~768 px width.
- No external assets (no CDNs, no icon fonts); icons as inline SVG or Unicode.
- Small toast (bottom-right, auto-hide after 3 s) for confirmations and generic errors.
- Buttons show disabled states clearly; every control has a visible focus state.

### 11.2 Run tab (ready to use)

Layout: a compact control bar on top, the video viewer below taking most of the space.

**Control bar**

1. **Source** — segmented control: `Video file` | `Sample videos` | `Camera` (`Sample videos` is hidden if the folder has no videos; `Camera` is hidden if no cameras were found).
   - `Video file`: a drop zone / file button showing the selected file name (`Choose a video or drop it here`).
   - `Sample videos`: a gallery card appears under the control bar (responsive grid of 160 px+ cards with thumbnail and name; the selected card is highlighted in the accent color).
   - `Camera`: a dropdown `Camera 0`, `Camera 1`, … plus a small refresh button.
2. **Process** (primary button) — enabled when a valid source is selected and no job is running.
3. **Stop** — enabled only while a job is `loading`/`running`.
4. **Download** — enabled once a job ended (`finished`/`stopped`/`error` with an output file); it links to `/download/<output>`.

A one-line summary of the active setup is shown under the bar in muted text, e.g. `YOLOE-26 · Small · CPU · 3 classes`, so the user knows what will run without opening Settings.

**Viewer**

- Dark area with the MJPEG `<img>` / player (object-fit: contain). **Its height adapts to the window**: the Run tab is a full-height flex column (`100dvh` minus top bar and padding) and the viewer takes all the remaining height (minimum 180 px), so controls, gallery, video, progress and status fit on screen without scrolling. Below that minimum (very small windows) the page scrolls.
- Before processing: player or live camera preview as described in §6.4.
- Idle placeholder (nothing selected): `Select a source and click Process`.
- While loading: `Loading model…` (first run may download weights).
- **Video jobs:** progress bar under the viewer with `42%` and `ETA 01:23`.
- **Webcam jobs:** a small red-dot `Live` badge instead of progress.
- Status line: `Processing on CPU · 14.2 FPS`, `Finished`, `Stopped`, or the error message in red; plus `GPU not available — running on CPU` when applicable.

Starting a new job resets progress, status and the Download button.

### 11.3 Settings tab

Organized in four cards with a single **Save** button at the bottom (sticky). Save is enabled only when there are unsaved changes; a `Saved` toast confirms success. While a job runs, all controls are disabled and a notice reads: **`Settings are locked while processing.`**

**Card 1 — General**

- **Project name**: text input (max 40 chars, placeholder `e.g. Spills & Falls`). Saving updates the top bar and the browser tab title immediately. An empty name is rejected on Save.
- **Developer tools**: checkbox **Enable batch mode** (off by default) with an ⓘ tooltip (§6.5).

**Card 2 — Model**

- **Model**: select with `YOLOE-26`, `YOLO-World v2`, `SAM 3.1`. SAM 3.1 is disabled with hover `Weights not found in models/` when weights are missing.
- **Variant**: select with the variant labels of the chosen model (`Nano`, `Small`, `Medium`, `Large`, `XLarge` as applicable). **Disabled when SAM 3.1 is selected.** Changing the model resets the variant to `Small` (or `default` for SAM).
- **Device**: segmented control `CPU` | `GPU`. When GPU is selected and CUDA is unavailable, show inline: `GPU not available — CPU will be used`.

**Card 3 — Detection**

- **Confidence threshold**: range slider 0.05–0.95, step 0.05, with the value displayed next to it.
- **Overlap (IoU) threshold**: range slider 0–1, step 0.05, value displayed next to it, with an ⓘ tooltip: *Boxes of different classes that overlap more than this (intersection over union) are treated as the same object, and the class higher in the list wins. 1 disables the filter.*
- **Image size**: select `320`, `480`, `640`, `960`, `1280`. **Disabled when SAM 3.1 is selected.**

**Card 4 — Classes & alarm**

- Muted hint under the card title: *Drag to reorder. When boxes of different classes overlap, the class higher in the list wins.*
- **Classes** list, one row per class, **in priority order**: a drag handle (⋮⋮), text input (name, placeholder `e.g. fallen person`), native color picker (`<input type="color">`), and a delete (×) button (disabled when only one class remains).
- **Drag & drop reordering** with native HTML5 drag and drop: only the handle starts a drag (the row becomes `draggable` on pointer-down on the handle), so text inputs stay editable and selectable. While dragging, the source row is dimmed and an accent line shows where it will land (above when moving up, below when moving down). Disabled while processing. The new order is saved with **Save** like any other change; the alarm expression is unaffected because it refers to classes by name.
- **+ Add class** button below the list (new row gets a color from a small built-in palette, cycling).
- **Alarm condition**: text input with the ⓘ tooltip, clickable class chips and inline validation error as specified in §8.3.

### 11.4 Frontend behavior (app.js)

- On load: `GET /api/state` and `GET /api/cameras`; populate both tabs; if the server reports `busy`, resume polling and connect the stream.
- Keep a working copy of the config in JS; compare with the saved one to enable/disable Save.
- `fetch` for all calls; show `error` messages from the server.
- No frameworks; small helper functions (`$`, `api`, `toast`, `render…`).

---

## 12. Error handling

| Situation | Behavior |
|---|---|
| Model download fails (no internet) | Job → `error`: `Could not download model <file>. Check your internet connection.` |
| SAM selected but weights missing at start | Job → `error`: `SAM 3.1 weights not found in models/. See README.` |
| Video cannot be opened / 0 frames | `400` on start: `Could not open video file` |
| Camera cannot be opened or stops delivering frames | `error`: `Could not read from Camera <n>` (output kept if frames were written) |
| Unsupported file extension | `400`: `Unsupported file type` |
| Sample missing or invalid name | `400`: `Sample video not found` |
| Batch job while batch mode is disabled | `400`: `Batch mode is disabled in Settings` |
| Folder without videos (or missing) | `400`: `No videos found in the folder` |
| A video of a batch cannot be opened | Skipped; listed as failed in the final status; the batch goes on |
| Folder dialog unavailable (`tkinter` missing) | `500`: `Could not open the folder dialog: tkinter is not available (see README)` |
| Browser cannot play the selected video | Notice in the viewer (§6.4); processing still allowed |
| Camera busy (preview did not release it in time) | Job → `error`: `Could not read from Camera <n>` |
| Start while running | `409`: `A job is already running` |
| Save config while running | `409`: `Settings are locked while processing` |
| Invalid config | `400` with the field-specific message (§7.2) |
| Unexpected exception in worker | Job → `error` with the exception message; server keeps running |

---

## 13. Dependencies — `requirements.txt`

```
flask>=3.0
ultralytics>=8.4.0
clip @ git+https://github.com/ultralytics/CLIP.git
```

- OpenCV, NumPy and PyTorch come with Ultralytics.
- No other dependencies are allowed without justification.

---

## 14. README.md (minimum content)

1. **What it is** — one paragraph + feature bullets; states that the app is generic and that Spills & Falls is the example configuration (with how to adapt it to another use case).
2. **Prerequisites** — Python 3.11+, uv, Git.
3. **Installation**
   ```bash
   uv venv .venv
   # Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
   uv pip install -r requirements.txt
   ```
4. **GPU (optional)** — on Windows, `pip`/`uv` install a **CPU-only** PyTorch by default. To use an NVIDIA GPU, install the CUDA build first, from the selector at pytorch.org, e.g.:
   ```bash
   uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   uv pip install -r requirements.txt
   ```
   Check with `python -c "import torch; print(torch.cuda.is_available())"`.
5. **SAM 3.1 weights (optional, manual)** — request access at `https://huggingface.co/facebook/sam3.1`, download `sam3.1_multiplex.pt` once approved, and place it in `models/`. Until then, SAM 3.1 appears disabled in Settings.
6. **Run** — `python app.py` and open `http://127.0.0.1:5000`.
7. **Usage** — Run tab (source → Process → Stop/Download) and Settings tab (model, device, classes, alarm syntax with examples).
8. **Folders** — `models/` (weights, downloaded on first use), `outputs/` (processed videos), `uploads/` (temporary), `sample_videos/` (gallery inputs).
9. **Notes / limitations** — first run downloads weights and text encoders (YOLOE-26 encoder ≈ 254 MB); detection quality for prompts like `liquid spill` / `fallen person` may be limited (see §16).

---

## 15. Acceptance criteria

**Setup**
- [ ] Fresh clone + README steps install and run without errors on Windows with Python 3.11+.
- [ ] After using each YOLO model once, the project root contains no `.pt`/`.ts` files; all are in `models/`.
- [ ] `config.json` is created with the defaults of §7.1 on first run.
- [ ] An existing `config.json` without `title` keeps all its settings and shows `Spills & Falls`.
- [ ] Changing the project name in Settings updates the top bar and the browser tab title, and persists after a restart.

**Run tab**
- [ ] The app opens on the Run tab.
- [ ] On common screens (≥ 1024×640) the whole Run tab fits without scrolling; the viewer grows or shrinks with the window.
- [ ] Uploading a video and clicking Process shows the processed video live in the page.
- [ ] Selecting a video (upload or sample) plays it in the viewer before processing; selecting a camera shows its live feed.
- [ ] Videos placed in `sample_videos/` appear in the gallery with thumbnails and can be processed; they are never deleted.
- [ ] FPS is shown in the status line while processing (video and webcam) and does not appear in the output video.
- [ ] Starting a webcam job while its preview is open works (the camera is never opened twice).
- [ ] Progress % and ETA are shown and update for video files; not shown for webcam.
- [ ] Each connected camera appears as `Camera N`; with no camera, the Camera option is hidden.
- [ ] Webcam processing is shown in the page (no OpenCV window) and runs until Stop.
- [ ] Stop works mid-video and mid-webcam; Download then returns the partial video.
- [ ] Download is enabled at the end and returns `<stem>_processed_<model>_conf<NN>.mp4`; other outputs remain in `outputs/`.
- [ ] Every mode names its output `<stem>_processed_<model>_conf<NN>.mp4` (e.g. `aisle_processed_yoloe-26s_conf25.mp4`).

**Batch mode**
- [ ] Batch mode is off by default and the `Folder (batch)` source only appears after enabling it in Settings and saving.
- [ ] **Choose folder…** opens the native folder dialog; the chosen path and the number of videos found are shown; Process needs at least one video.
- [ ] Only first-level videos are processed (subfolders and non-video files are ignored), with the model loaded once, and all results land in `outputs/`.
- [ ] Status shows `Video i of n · name`, FPS, and overall progress and ETA; a broken video is skipped and reported; Stop ends the batch keeping what was processed; Download stays disabled.

**Detection & alarm**
- [ ] Boxes use each class's color and show `name confidence`.
- [ ] With the defaults, a frame with a fallen person or a liquid spill shows the red `ALARM` band; a frame with only standing people does not.
- [ ] The band is present in the downloaded video on exactly the frames where the condition held.
- [ ] Expressions with `and`, `or`, `not` and nested parentheses evaluate correctly; invalid expressions or unknown classes are rejected on Save with an inline message.
- [ ] Two boxes of different classes on the same object with IoU above the threshold produce a single box with the class that is higher in the list; with threshold `1` both are drawn.
- [ ] Boxes of the same class are never merged by the overlap filter.
- [ ] The alarm only considers the boxes that survive the overlap filter.
- [ ] Classes can be reordered by dragging the handle; the order persists after Save and a restart; an existing `config.json` without `iou` loads with `0.7`.

**Settings**
- [ ] Variants are listed from smallest to largest (Nano, Small, Medium, Large, XLarge).
- [ ] Model, variant, device, confidence, image size, classes, colors and alarm are saved to `config.json` and survive a restart.
- [ ] Variant and image size are disabled when SAM 3.1 is selected.
- [ ] SAM 3.1 is disabled with hover `Weights not found in models/` when the file is missing, and works when present.
- [ ] Selecting GPU on a machine without CUDA runs on CPU and shows the fallback notice.
- [ ] Settings are locked while processing; saved changes apply to the next job.
- [ ] Clicking a class chip inserts its name into the alarm field.

**Code**
- [ ] Exactly the files listed in §4 (plus auto-created folders/config).
- [ ] Line budgets of §3.2 respected.
- [ ] Only the dependencies of §13.

---

## 16. Risks and assumptions

| Risk | Impact | Mitigation |
|---|---|---|
| Open-vocabulary models detect `person` well but prompts like `liquid spill` or `fallen person` may have **low precision/recall**, especially with YOLO-World | False alarms or missed events | Documented; user can tune confidence, model and prompt wording. Not production-grade out of the box |
| Frame-by-frame detection without temporal filtering | Alarm banner may flicker on borderline detections | Accepted for v1 (explicit decision) |
| SAM 3.1 is heavy; Ultralytics supports the 3.1 checkpoint for image prediction only | Very low fps, especially on CPU | Processed per frame as images; no warning in UI (explicit decision) |
| SAM 3.1 weights are gated | Users cannot use SAM without manual steps | Disabled option + README instructions |
| First `set_classes()` downloads large encoders | First job starts slowly | `Loading model…` status; README note |
| `contextlib.chdir` changes the process cwd | Could affect relative paths elsewhere | All paths absolute; only used at job start; single job at a time |
| Default PyTorch on Windows is CPU-only | GPU never used | README GPU section |
| `mp4v`, AVI, MKV are not playable in browsers | Selected video cannot be previewed in the player | Viewer notice; processing unaffected; thumbnails generated server-side |
| A camera can only be opened by one consumer at a time | Preview and job could clash | `camera_lock` + preview auto-stop (§6.2) |
| Webcam probing (`0..4`) can take a few seconds on some systems | Slower page load | `CAP_DSHOW` on Windows; probe on load and on refresh only |
| The folder dialog is opened by the server | Only usable when the browser runs on the server machine; needs `tkinter` | Batch mode is a local developer tool; clear error otherwise |
| Output names have no timestamp | Re-processing an input with the same model and confidence overwrites the previous result | Explicit decision; change model or confidence to keep both |

---

## 17. Future versions (backlog)

- Alarm event log with timestamp and frame snapshot.
- Count-based conditions (`standing person >= 3`).
- RTSP / IP camera sources.
- Temporal alarm filtering (N consecutive frames).
- Optional mask drawing for segmentation models.
- Docker image.
