"""Real-time open-vocabulary video analytics with Ultralytics + Flask (example use case: Spills & Falls)."""
import ast
import contextlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # silence camera-probing warnings
import cv2
import torch
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR, OUTPUTS_DIR, UPLOADS_DIR, SAMPLES_DIR = (BASE_DIR / d for d in ("models", "outputs", "uploads", "sample_videos"))
CONFIG_PATH = BASE_DIR / "config.json"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMG_SIZES = (320, 480, 640, 960, 1280)
CAM_BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
FONT = cv2.FONT_HERSHEY_SIMPLEX
MJPEG = "multipart/x-mixed-replace; boundary=frame"
MODELS = {
    "yoloe": {"label": "YOLOE-26", "variants": {k: f"yoloe-26{k}-seg.pt" for k in "nsmlx"}},
    "world": {"label": "YOLO-World v2", "variants": {k: f"yolov8{k}-worldv2.pt" for k in "smlx"}},
    "sam": {"label": "SAM 3.1", "variants": {"default": "sam3.1_multiplex.pt"}},
}
DEFAULT_CONFIG = {
    "title": "Spills & Falls",
    "model": "yoloe", "variant": "s", "device": "cpu", "conf": 0.25, "iou": 0.7, "imgsz": 640, "batch": False,
    "classes": [
        {"name": "standing person", "color": "#22c55e"},
        {"name": "fallen person", "color": "#ef4444"},
        {"name": "liquid spill", "color": "#3b82f6"},
    ],
    "alarm": "fallen person or liquid spill",
}
ALLOWED_NODES = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.Name, ast.Load)

for d in (MODELS_DIR, OUTPUTS_DIR, UPLOADS_DIR, SAMPLES_DIR):
    d.mkdir(exist_ok=True)

app = Flask(__name__)
app.json.sort_keys = False  # keep model variants ordered from smallest to largest
lock, stop_event, camera_lock, picker_lock = threading.Lock(), threading.Event(), threading.Lock(), threading.Lock()
state = {"status": "idle", "source": None, "progress": None, "eta": None, "alarm": False,
         "fps": None, "device": None, "gpu_fallback": False, "output": None, "error": None, "batch": None}
frame = {"part": None, "id": 0}
preview = {"id": 0}  # only the newest camera preview stream keeps running
cameras: list[int] = []


# ---------- Configuration ----------

def sam_available() -> bool:
    return (MODELS_DIR / MODELS["sam"]["variants"]["default"]).exists()


def compile_alarm(expr: str, names: list[str]):
    """Compile an alarm expression over class names into a code object (None if empty)."""
    text, names = " ".join(expr.lower().split()), [" ".join(n.lower().split()) for n in names]
    by_length = sorted(range(len(names)), key=lambda k: -len(names[k]))
    tokens, i = [], 0
    while i < len(text):
        if text[i] in " ()":
            tokens.append(text[i].strip())
            i += 1
            continue
        k = next((k for k in by_length if re.match(re.escape(names[k]) + r"\b", text[i:])), None)
        m = re.match(r"(and|or|not)\b", text[i:])
        if k is None and not m:
            raise ValueError(f'Unknown term near "{text[i:i + 20]}"', "alarm")
        tokens.append(f"c{k}" if k is not None else m[1])
        i += len(names[k]) if k is not None else m.end()
    source = " ".join(t for t in tokens if t)
    if not source:
        return None
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError:
        raise ValueError("Invalid alarm expression", "alarm") from None
    if not all(isinstance(n, ALLOWED_NODES) for n in ast.walk(tree)):
        raise ValueError("Invalid alarm expression", "alarm")
    return compile(tree, "<alarm>", "eval")


def validate(c: dict, check_sam: bool = True) -> dict:
    """Return a normalized copy of the config or raise ValueError(message[, field])."""
    title = " ".join(str(c.get("title", DEFAULT_CONFIG["title"])).split())  # optional in older config files
    if not 0 < len(title) <= 40:
        raise ValueError("Project name must have between 1 and 40 characters")
    model, variant = c.get("model"), c.get("variant")
    if model not in MODELS or variant not in MODELS[model]["variants"]:
        raise ValueError("Invalid model or variant")
    if model == "sam" and check_sam and not sam_available():
        raise ValueError("SAM 3.1 weights not found in models/")
    conf, imgsz = round(float(c.get("conf")), 2), int(c.get("imgsz"))
    iou = round(float(c.get("iou", DEFAULT_CONFIG["iou"])), 2)  # optional in older config files
    batch = c.get("batch", False)
    if not isinstance(batch, bool):
        raise ValueError("Invalid batch mode value")
    if c.get("device") not in ("cpu", "gpu") or not 0.05 <= conf <= 0.95 or imgsz not in IMG_SIZES or not 0 <= iou <= 1:
        raise ValueError("Invalid device, confidence, overlap threshold or image size")
    classes = []
    for item in c.get("classes") or []:
        name, color = " ".join(str(item.get("name", "")).split()), str(item.get("color", "")).lower()
        if not 0 < len(name) <= 40:
            raise ValueError("Class names must have between 1 and 40 characters")
        if re.search(r"[()]|\b(and|or|not)\b", name, re.I):
            raise ValueError(f'Class "{name}" cannot contain parentheses or the words and, or, not')
        if not re.fullmatch(r"#[0-9a-f]{6}", color):
            raise ValueError(f'Invalid color for class "{name}"')
        classes.append({"name": name, "color": color})
    names = [x["name"].lower() for x in classes]
    if not 1 <= len(classes) <= 20 or len(set(names)) != len(names):
        raise ValueError("Define between 1 and 20 classes with unique names")
    alarm = " ".join(str(c.get("alarm", "")).split())
    compile_alarm(alarm, names)
    return {"title": title, "model": model, "variant": variant, "device": c["device"], "conf": conf, "iou": iou, "imgsz": imgsz, "batch": batch,
            "classes": classes, "alarm": alarm}


def load_config() -> dict:
    try:
        return validate(json.loads(CONFIG_PATH.read_text(encoding="utf-8")), check_sam=False)
    except (OSError, ValueError, TypeError, AttributeError):
        if CONFIG_PATH.exists():
            app.logger.warning("Invalid config.json, restoring defaults")
        CONFIG_PATH.write_text(json.dumps(DEFAULT_CONFIG, indent=2), encoding="utf-8")
        return json.loads(json.dumps(DEFAULT_CONFIG))


# ---------- Computer vision ----------

def load_model(cfg: dict, device: str):
    """Load the configured model with its text prompts and return a frame -> Boxes function."""
    weight, names = MODELS[cfg["model"]]["variants"][cfg["variant"]], [c["name"] for c in cfg["classes"]]
    with contextlib.chdir(MODELS_DIR):  # weights and text encoders are downloaded to the cwd
        if cfg["model"] == "sam":
            from ultralytics.models.sam import SAM3SemanticPredictor
            predictor = SAM3SemanticPredictor(overrides=dict(
                model=str(MODELS_DIR / weight), task="segment", mode="predict", conf=cfg["conf"],
                device=device, half=device != "cpu", save=False, verbose=False))

            def infer(img):
                predictor.set_image(img)
                return predictor(text=names)[0].boxes
            return infer
        from ultralytics import YOLOE, YOLOWorld
        model = (YOLOE if cfg["model"] == "yoloe" else YOLOWorld)(weight)
        model.set_classes(names)
    return lambda img: model.predict(img, conf=cfg["conf"], imgsz=cfg["imgsz"], device=device, verbose=False)[0].boxes


def box_iou(a: list[float], b: list[float]) -> float:
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def filter_overlaps(boxes, threshold: float) -> list[tuple]:
    """Treat boxes of different classes with IoU above the threshold as one object.

    The class higher in the settings list wins (lower index), then the higher confidence.
    Same-class overlaps are left to the model's own NMS. A threshold of 1 disables the filter.
    """
    detections = sorted(zip(boxes.xyxy.tolist(), boxes.cls.int().tolist(), boxes.conf.tolist()), key=lambda d: (d[1], -d[2]))
    kept = []
    for box, k, conf in detections:
        if all(k == k2 or box_iou(box, b2) <= threshold for b2, k2, _ in kept):
            kept.append((box, k, conf))
    return kept


def draw_detections(img, detections: list[tuple], classes: list[dict]) -> set[int]:
    """Draw boxes with 'name conf' labels; return the indices of the detected classes."""
    s = min(img.shape[:2])
    thickness, scale = max(2, round(s / 300)), max(0.5, s / 1000)
    found = set()
    for box, k, conf in detections:
        x1, y1, x2, y2 = map(int, box)
        if k >= len(classes):
            continue
        found.add(k)
        color = tuple(int(classes[k]["color"][i:i + 2], 16) for i in (5, 3, 1))  # hex -> BGR
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        label = f"{classes[k]['name']} {conf:.2f}"
        (tw, th), base = cv2.getTextSize(label, FONT, scale, 1)
        top = y1 - th - base - 6 if y1 - th - base - 6 >= 0 else y1
        cv2.rectangle(img, (x1, top), (x1 + tw + 8, top + th + base + 6), color, -1)
        text_color = (0, 0, 0) if 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2] > 150 else (255, 255, 255)
        cv2.putText(img, label, (x1 + 4, top + th + 3), FONT, scale, text_color, 1, cv2.LINE_AA)
    return found


def draw_alarm(img) -> None:
    h, w = img.shape[:2]
    bh = max(40, round(0.08 * h))
    scale, thickness = bh / 45, max(2, round(bh / 20))
    cv2.rectangle(img, (0, 0), (w, bh), (0, 0, 220), -1)
    (tw, th), _ = cv2.getTextSize("ALARM", FONT, scale, thickness)
    cv2.putText(img, "ALARM", ((w - tw) // 2, (bh + th) // 2), FONT, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def probe_cameras() -> list[int]:
    found = []
    for i in range(5):
        cap = cv2.VideoCapture(i, CAM_BACKEND)
        if cap.isOpened() and cap.read()[0]:
            found.append(i)
        cap.release()
    return found


# ---------- Processing job ----------

def set_state(**values) -> None:
    with lock:
        state.update(values)


def is_busy() -> bool:
    return state["status"] in ("loading", "running")


def mjpeg_part(img) -> bytes:
    jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    return b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"


def publish(img) -> None:
    part = mjpeg_part(img)
    with lock:
        frame.update(part=part, id=frame["id"] + 1)


def output_path(stem: str, cfg: dict) -> Path:
    """outputs/<stem>_processed_<model>_conf<NN>.mp4, e.g. aisle_processed_yoloe-26s_conf25.mp4."""
    tag = {"yoloe": f"yoloe-26{cfg['variant']}", "world": f"yolo-worldv2-{cfg['variant']}", "sam": "sam3-1"}[cfg["model"]]
    return OUTPUTS_DIR / f"{stem}_processed_{tag}_conf{round(cfg['conf'] * 100)}.mp4"


def safe_stem(name: str) -> str:
    return re.sub(r"[^\w-]+", "_", Path(name).stem).strip("_") or "video"


def list_videos(folder: Path) -> list[Path]:
    """Videos in the first level of a folder (no recursion), sorted by name."""
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS) if folder.is_dir() else []


def frame_count(path) -> int:
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return max(total, 0)


def process_video(cfg: dict, camera: bool, target, out_path: Path, infer, alarm, p: dict) -> bool:
    """Process one video file or camera into out_path. Return True if a file was written.

    p carries the progress shared by every video of a job: total/done frames, start time and smoothed fps.
    """
    cap = cv2.VideoCapture(target, CAM_BACKEND) if camera else cv2.VideoCapture(str(target))
    writer, buffer, t0 = None, [], time.time()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    def open_writer(rate: float):
        h, w = buffer[0].shape[:2]
        wr = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), rate, (w, h))
        for img in buffer:
            wr.write(img)
        buffer.clear()
        set_state(output=out_path.name)
        return wr

    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not read from Camera {target}" if camera else f"Could not open {Path(target).name}")
        last = t0
        while not stop_event.is_set():
            ok, img = cap.read()
            if not ok:
                if camera:
                    raise RuntimeError(f"Could not read from Camera {target}")
                break
            found = draw_detections(img, filter_overlaps(infer(img), cfg["iou"]), cfg["classes"])  # alarm uses the filtered boxes
            on = bool(alarm and eval(alarm, {"__builtins__": {}}, {f"c{k}": k in found for k in range(len(cfg["classes"]))}))
            if on:
                draw_alarm(img)
            if writer:
                writer.write(img)
            else:
                buffer.append(img)
                if not camera or len(buffer) == 20:  # webcam: measure real fps on the first frames
                    writer = open_writer(fps if not camera else len(buffer) / (time.time() - t0))
            publish(img)
            now = time.time()
            p["done"], rate, last = p["done"] + 1, 1 / max(now - last, 1e-6), now
            p["fps"] = rate if p["fps"] is None else 0.9 * p["fps"] + 0.1 * rate  # smoothed, shown in the UI only
            eta = round((now - p["t0"]) / p["done"] * (p["total"] - p["done"])) if p["done"] >= 5 else None
            set_state(alarm=on, fps=round(p["fps"], 1),
                      **({"progress": min(p["done"] / p["total"], 1.0), "eta": eta} if p["total"] else {}))
    finally:
        if buffer and not writer:
            writer = open_writer(len(buffer) / max(time.time() - t0, 1e-3))
        if writer:
            writer.release()
        cap.release()
    return writer is not None


def run_job(cfg: dict, source: str, items: list[tuple]) -> None:
    """Load the model once and process each (target, out_path) in order.

    source: "video" (one file), "camera" (one webcam) or "batch" (every video of a folder).
    In a batch, a video that fails is skipped and the rest go on.
    """
    status, error, has_camera, saved, failed = "finished", None, False, 0, []
    try:
        gpu = cfg["device"] == "gpu"
        device = "0" if gpu and torch.cuda.is_available() else "cpu"
        set_state(device=device, gpu_fallback=gpu and device == "cpu")
        if cfg["model"] == "sam" and not sam_available():
            raise RuntimeError("SAM 3.1 weights not found in models/. See README.")
        weight = MODELS[cfg["model"]]["variants"][cfg["variant"]]
        try:
            infer = load_model(cfg, device)
        except Exception as e:
            raise RuntimeError(f"Could not load model {weight}: {e}") from e
        alarm = compile_alarm(cfg["alarm"], [c["name"] for c in cfg["classes"]])
        camera = source == "camera"
        if camera:
            has_camera = camera_lock.acquire(timeout=5)  # wait until the preview releases the camera
        progress = {"total": 0 if camera else sum(frame_count(t) for t, _ in items), "done": 0, "t0": time.time(), "fps": None}
        set_state(status="running")
        for i, (target, out_path) in enumerate(items):
            if stop_event.is_set():
                break
            if source == "batch":
                set_state(batch={"index": i + 1, "count": len(items), "name": Path(target).name, "saved": saved, "failed": failed})
            try:
                saved += process_video(cfg, camera, target, out_path, infer, alarm, progress)
            except Exception as e:
                if source != "batch":
                    raise
                failed.append(Path(target).name)
                app.logger.warning("Batch: skipped %s (%s)", target, e)
    except Exception as e:
        status, error = "error", str(e)
    if status == "finished" and stop_event.is_set():
        status = "stopped"
    if has_camera:
        camera_lock.release()
    for target, _ in items:
        if source == "video" and Path(target).parent == UPLOADS_DIR:  # never delete sample or batch videos
            Path(target).unlink(missing_ok=True)
    if source == "batch":
        set_state(batch={**(state["batch"] or {}), "saved": saved, "failed": failed})
    set_state(status=status, error=error, eta=None, fps=None,
              **({"progress": 1.0} if status == "finished" and not camera else {}))


# ---------- Routes ----------

def error(message: str, code: int = 400, field: str | None = None):
    return jsonify(error=message, field=field), code


@app.get("/")
def index():
    return render_template("index.html", title=load_config()["title"])


@app.get("/api/state")
def api_state():
    return jsonify(config=load_config(), models=MODELS, sam_available=sam_available(),
                   cuda=torch.cuda.is_available(), busy=is_busy())


@app.get("/api/cameras")
def api_cameras():
    global cameras
    if not is_busy():
        preview["id"] += 1  # stop any preview so its camera can be probed
        with camera_lock:
            cameras = probe_cameras()
    return jsonify(cameras=cameras)


@app.get("/api/samples")
def api_samples():
    return jsonify(samples=[p.name for p in list_videos(SAMPLES_DIR)])


@app.post("/api/pick-folder")
def api_pick_folder():
    """Open the OS folder dialog (the app runs locally, so it shows on the user's screen) and list its videos."""
    if not picker_lock.acquire(blocking=False):
        return error("A folder dialog is already open", 409)
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)  # show the dialog in front of the browser
        folder = filedialog.askdirectory(parent=root, title="Choose a folder with videos", mustexist=True)
        root.destroy()
    except Exception:
        return error("Could not open the folder dialog: tkinter is not available (see README)", 500)
    finally:
        picker_lock.release()
    if not folder:
        return jsonify(folder=None, videos=[])
    return jsonify(folder=str(Path(folder)), videos=[p.name for p in list_videos(Path(folder))])


@app.get("/samples/<path:name>")
def sample_video(name: str):
    return send_from_directory(SAMPLES_DIR, name)


@app.get("/thumb/<path:name>")
def sample_thumbnail(name: str):
    """Gallery thumbnail made with OpenCV, so it works for formats the browser cannot play."""
    cap = cv2.VideoCapture(str(SAMPLES_DIR / Path(name).name))
    cap.set(cv2.CAP_PROP_POS_FRAMES, cap.get(cv2.CAP_PROP_FRAME_COUNT) // 10)
    ok, img = cap.read()
    cap.release()
    if not ok:
        return error("Thumbnail not available", 404)
    img = cv2.resize(img, (320, round(320 * img.shape[0] / img.shape[1])))
    return Response(cv2.imencode(".jpg", img)[1].tobytes(), mimetype="image/jpeg")


@app.get("/preview/<int:index>")
def camera_preview(index: int):
    """Raw live feed of a camera (no inference), shown before processing."""
    with lock:
        preview["id"] += 1
        me = preview["id"]

    def frames():
        if not camera_lock.acquire(timeout=3):
            return
        cap = cv2.VideoCapture(index, CAM_BACKEND)
        try:
            while preview["id"] == me and not is_busy():
                ok, img = cap.read()
                if not ok:
                    break
                yield mjpeg_part(img)
        finally:
            cap.release()
            camera_lock.release()
    return Response(frames(), mimetype=MJPEG)


@app.post("/api/config")
def api_config():
    if is_busy():
        return error("Settings are locked while processing", 409)
    try:
        cfg = validate(request.get_json(force=True, silent=True) or {})
    except (ValueError, TypeError, AttributeError) as e:
        return error(str(e.args[0]), field=e.args[1] if len(e.args) > 1 else None)
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return jsonify(cfg)


@app.post("/api/start")
def api_start():
    if is_busy():
        return error("A job is already running", 409)
    kind, cfg = request.form.get("source"), load_config()
    if kind == "folder":
        videos = list_videos(Path(request.form.get("folder", "")))
        if not cfg["batch"]:
            return error("Batch mode is disabled in Settings")
        if not videos:
            return error("No videos found in the folder")
        source, items = "batch", [(v, output_path(safe_stem(v.name), cfg)) for v in videos]
    elif kind == "camera":
        if not request.form.get("camera", "").isdigit():
            return error("Invalid camera")
        source, index = "camera", int(request.form["camera"])
        items = [(index, output_path(f"camera{index}", cfg))]
    else:
        if kind == "sample":
            target = SAMPLES_DIR / Path(request.form.get("name", "")).name
            if not target.is_file() or target.suffix.lower() not in VIDEO_EXTS:
                return error("Sample video not found")
            original = target
        else:
            file = request.files.get("file")
            original = Path(file.filename if file else "")
            if original.suffix.lower() not in VIDEO_EXTS:
                return error("Unsupported file type")
            target = UPLOADS_DIR / f"{time.time_ns()}{original.suffix.lower()}"
            file.save(target)
        source, items = "video", [(target, output_path(safe_stem(original.name), cfg))]
        cap = cv2.VideoCapture(str(target))
        ok = cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0
        cap.release()
        if not ok:
            if target.parent == UPLOADS_DIR:
                target.unlink(missing_ok=True)
            return error("Could not open video file")
    with lock:
        if is_busy():
            return error("A job is already running", 409)
        state.update(status="loading", source=source, progress=None if source == "camera" else 0.0, eta=None,
                     fps=None, alarm=False, output=None, error=None, batch=None)
        frame.update(part=None)
    stop_event.clear()
    threading.Thread(target=run_job, args=(cfg, source, items), daemon=True).start()
    return jsonify(ok=True)


@app.post("/api/stop")
def api_stop():
    stop_event.set()
    return jsonify(ok=True)


@app.get("/api/status")
def api_status():
    with lock:
        return jsonify(state)


@app.get("/stream")
def stream():
    def frames():
        last = None
        while True:
            with lock:
                fid, part, busy = frame["id"], frame["part"], is_busy()
            if part and fid != last:
                last = fid
                yield part
            elif not busy:
                break
            time.sleep(0.03)
    return Response(frames(), mimetype=MJPEG)


@app.get("/download/<path:name>")
def download(name: str):
    return send_from_directory(OUTPUTS_DIR, name, as_attachment=True)


if __name__ == "__main__":
    load_config()
    app.run(host="127.0.0.1", port=5000, threaded=True)
