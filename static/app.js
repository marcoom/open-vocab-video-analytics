const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const VARIANTS = { n: "Nano", s: "Small", m: "Medium", l: "Large", x: "XLarge" };
const PALETTE = ["#22c55e", "#ef4444", "#3b82f6", "#f59e0b", "#a855f7", "#14b8a6", "#ec4899", "#64748b"];
let models = {}, cuda = false, samAvailable = false, saved = null, cfg = null;
let source = "video", file = null, fileUrl = null, sample = null, showResult = false, galleryOpen = true, overlayText = "";
let folder = null, folderVideos = [], jobSource = null;
let status = "idle", output = null, pollTimer = null;
const BLANK = "data:image/gif;base64,R0lGODlhAQABAAAAACw=";  // replacing a src closes its stream

const busy = () => status === "loading" || status === "running";
const dirty = () => JSON.stringify(cfg) !== JSON.stringify(saved);
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const pad = (n) => String(n).padStart(2, "0");
const fmt = (s) => s == null ? "--:--" : (s >= 3600 ? `${Math.floor(s / 3600)}:` : "") + `${pad(Math.floor(s % 3600 / 60))}:${pad(s % 60)}`;

async function api(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw Object.assign(new Error(data.error || res.statusText), { field: data.field });
  return data;
}

function toast(message, isError = false) {
  const t = $("#toast");
  t.textContent = message;
  t.className = `toast show${isError ? " error" : ""}`;
  clearTimeout(t.timer);
  t.timer = setTimeout(() => (t.className = "toast"), 3000);
}

function setSegmented(el, value) {
  el.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.value === value));
}

// ---------- Tabs ----------
$$(".tab").forEach((tab) => (tab.onclick = () =>
  $$(".tab, .panel").forEach((el) => el.classList.toggle("active", el === tab || el.id === tab.dataset.tab))));

// ---------- Run tab ----------
function renderSource() {
  setSegmented($("#source"), source);
  $("#drop").hidden = source !== "video";
  $("#camera-pick").hidden = source !== "camera";
  $("#folder-pick").hidden = source !== "folder";
  $("#gallery-wrap").hidden = source !== "sample";
  renderGallery();
  renderControls();
}

// The gallery collapses to a one-line bar showing the chosen sample, leaving more room for the video.
function renderGallery() {
  $("#gallery").hidden = !galleryOpen;
  $("#gallery-toggle").textContent = galleryOpen ? "Hide gallery" : "Show gallery";
  $("#picked-name").textContent = sample || "Choose a sample video";
  $("#picked-thumb").hidden = !sample;
  if (sample) setSrc($("#picked-thumb"), `/thumb/${encodeURIComponent(sample)}`);
}

function setSrc(el, url) {
  if (el.dataset.url === url) return;
  el.dataset.url = url;
  if (url) el.src = url;
  else if (el.tagName === "IMG") el.src = BLANK;
  else { el.removeAttribute("src"); el.load(); }
}

// The viewer shows the processed stream, the raw camera preview or a player for the selected video.
function renderViewer() {
  const cam = $("#camera").value, img = $("#stream"), player = $("#player");
  const mode = busy() || showResult ? "result"
    : source === "camera" && cam !== "" ? "preview"
    : (source === "video" && file) || (source === "sample" && sample) ? "player" : "empty";
  if (mode === "preview") setSrc(img, `/preview/${cam}`);
  else if (mode !== "result") setSrc(img, "");
  if (mode === "player") setSrc(player, source === "video" ? fileUrl : `/samples/${encodeURIComponent(sample)}`);
  else player.pause();
  img.hidden = mode !== "result" && mode !== "preview";
  player.hidden = mode !== "player";
  $("#fullscreen").hidden = img.hidden;
  $("#overlay").hidden = mode !== "result" || !overlayText;
  $("#overlay").textContent = overlayText;
  $("#placeholder").hidden = mode !== "empty" && status !== "loading";
  $("#placeholder").textContent = status === "loading" ? "Loading model…" : "Select a source and click Process";
}

function renderControls() {
  const ready = { video: !!file, sample: !!sample, camera: $("#camera").value !== "", folder: folderVideos.length > 0 }[source];
  $("#process").disabled = busy() || !ready;
  $("#stop").disabled = !busy();
  const canDownload = !busy() && !!output && jobSource !== "batch";  // batch results stay in outputs/
  $("#download").classList.toggle("disabled", !canDownload);
  $("#download").href = canDownload ? `/download/${encodeURIComponent(output)}` : "#";
  [...$$("#source button, .sample"), $("#file"), $("#camera"), $("#refresh"), $("#choose-folder")].forEach((el) => (el.disabled = busy()));
  $("#drop").classList.toggle("disabled", busy());
  $("#settings-form").disabled = busy();
  $("#locked").hidden = !busy();
  $("#save").disabled = busy() || !dirty();
}

function renderTitle() {
  $("#brand-name").textContent = document.title = saved.title;
}

// The batch source only exists when batch mode is enabled (and saved) in Settings.
function renderBatchOption() {
  $("#folder-option").hidden = !saved.batch;
  if (!saved.batch && source === "folder") source = "video";
  renderSource();
}

function renderSummary() {
  const device = saved.device === "gpu" && cuda ? "GPU" : "CPU";
  const variant = saved.model === "sam" ? [] : [VARIANTS[saved.variant]];
  const n = saved.classes.length;
  $("#summary").textContent = [models[saved.model].label, ...variant, device, `${n} class${n > 1 ? "es" : ""}`].join(" · ");
}

function renderStatus(s) {
  status = s.status;
  output = s.output;
  jobSource = s.source;
  const video = s.source === "video" || s.source === "batch", b = s.batch;
  $("#progress").hidden = !video || status === "idle";
  $("#live").hidden = !(s.source === "camera" && busy());
  if (video && s.progress != null) {
    const p = Math.round(s.progress * 100);
    $("#bar-fill").style.width = `${p}%`;
    $("#percent").textContent = `${p}%`;
    $("#eta").textContent = busy() ? `ETA ${fmt(s.eta)}` : "";
  }
  const device = s.device === "cpu" ? "CPU" : "GPU";
  const current = b && busy() ? `Video ${b.index} of ${b.count} · ${b.name} · ` : "";
  const result = b ? ` · ${b.saved} video${b.saved === 1 ? "" : "s"} saved to outputs/`
    + (b.failed.length ? ` · ${b.failed.length} failed: ${b.failed.join(", ")}` : "") : "";
  const text = { idle: "", loading: "Loading model…", running: current + `Processing on ${device}` + (s.fps ? ` · ${s.fps.toFixed(1)} FPS` : ""),
    finished: "Finished" + result, stopped: "Stopped" + result, error: s.error + result }[status];
  $("#status").textContent = text + (s.gpu_fallback && busy() ? " · GPU not available — running on CPU" : "");
  $("#status").classList.toggle("error", status === "error");
  const progress = video && status === "running" && s.progress != null ? [`${Math.round(s.progress * 100)}%`, `ETA ${fmt(s.eta)}`] : [];
  overlayText = [text, ...progress].filter(Boolean).join(" · ");
  renderViewer();
  renderControls();
}

async function poll() {
  clearTimeout(pollTimer);
  const s = await api("/api/status").catch(() => null);
  if (s) renderStatus(s);
  if (!s || busy()) pollTimer = setTimeout(poll, 500);
}

function watchJob() {
  showResult = true;
  setSrc($("#stream"), `/stream?t=${Date.now()}`);
  poll();
}

// A new selection replaces the last result in the viewer.
function select(change) {
  change();
  showResult = false;
  renderSource();
  renderViewer();
}

async function loadCameras() {
  const { cameras } = await api("/api/cameras").catch(() => ({ cameras: [] }));
  const current = $("#camera").value;
  $("#camera").innerHTML = cameras.map((i) => `<option value="${i}">Camera ${i}</option>`).join("");
  if (cameras.map(String).includes(current)) $("#camera").value = current;
  $("#camera-option").hidden = !cameras.length;
  if (!cameras.length && source === "camera") source = "video";
  $("#stream").dataset.url = "";  // probing stopped the preview: reconnect it
  renderSource();
  renderViewer();
}

async function loadSamples() {
  const { samples } = await api("/api/samples").catch(() => ({ samples: [] }));
  $("#gallery").innerHTML = samples.map((name) => `
    <button class="sample" data-name="${esc(name)}" title="${esc(name)}">
      <img src="/thumb/${encodeURIComponent(name)}" alt="" loading="lazy">
      <span>${esc(name)}</span>
    </button>`).join("");
  $("#sample-option").hidden = !samples.length;
  if (!samples.length && source === "sample") source = "video";
  renderSource();
}

function pickFile(f) {
  if (!f || busy()) return;
  select(() => {
    file = f;
    if (fileUrl) URL.revokeObjectURL(fileUrl);
    fileUrl = URL.createObjectURL(f);
    $("#file-name").textContent = f.name;
  });
}

$("#source").onclick = (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  if (b.dataset.value === "sample" && source !== "sample") galleryOpen = !sample;
  select(() => (source = b.dataset.value));
};
$("#gallery-toggle").onclick = () => { galleryOpen = !galleryOpen; renderGallery(); };
$("#gallery").onclick = (e) => {
  const b = e.target.closest(".sample");
  if (!b) return;
  galleryOpen = false;
  select(() => (sample = b.dataset.name));
  $$(".sample").forEach((el) => el.classList.toggle("selected", el === b));
};
$("#camera").onchange = () => select(() => {});
const toggleFullscreen = () => document.fullscreenElement
  ? document.exitFullscreen() : $(".viewer").requestFullscreen().catch(() => {});
$("#fullscreen").onclick = toggleFullscreen;
$(".viewer").ondblclick = () => { if (!$("#stream").hidden) toggleFullscreen(); };
document.onfullscreenchange = () => {
  $("#fullscreen").innerHTML = document.fullscreenElement ? "&#x2715;" : "&#x26F6;";
  $("#fullscreen").title = document.fullscreenElement ? "Exit fullscreen (Esc)" : "Fullscreen (double-click)";
};
$("#player").onerror = () => {
  if (!$("#player").getAttribute("src")) return;
  $("#placeholder").textContent = "This format can't be played in the browser, but it can be processed.";
  $("#placeholder").hidden = false;
};
$("#file").onchange = () => pickFile($("#file").files[0]);
$("#drop").ondragover = (e) => { e.preventDefault(); $("#drop").classList.add("over"); };
$("#drop").ondragleave = () => $("#drop").classList.remove("over");
$("#drop").ondrop = (e) => { e.preventDefault(); $("#drop").classList.remove("over"); pickFile(e.dataTransfer.files[0]); };
$("#refresh").onclick = loadCameras;
$("#stop").onclick = () => api("/api/stop", { method: "POST" }).catch((e) => toast(e.message, true));
$("#process").onclick = async () => {
  const body = new FormData();
  body.append("source", source);
  if (source === "video") body.append("file", file);
  if (source === "sample") body.append("name", sample);
  if (source === "camera") body.append("camera", $("#camera").value);
  if (source === "folder") body.append("folder", folder);
  renderStatus({ status: "loading", source, progress: 0, output: null });
  try {
    await api("/api/start", { method: "POST", body });
    watchJob();
  } catch (e) {
    renderStatus({ status: "idle", source: null });
    toast(e.message, true);
  }
};

// ---------- Settings tab ----------
function renderSettings() {
  $("#title").value = cfg.title;
  $("#batch").checked = cfg.batch;
  $("#model").innerHTML = Object.entries(models).map(([key, m]) =>
    `<option value="${key}" ${key === "sam" && !samAvailable ? "disabled" : ""}>${m.label}</option>`).join("");
  $("#model").value = cfg.model;
  $("#sam-tip").hidden = samAvailable;
  const sam = cfg.model === "sam";
  $("#variant").innerHTML = sam ? "<option>—</option>" :
    Object.keys(models[cfg.model].variants).map((k) => `<option value="${k}">${VARIANTS[k]}</option>`).join("");
  if (!sam) $("#variant").value = cfg.variant;
  $("#variant").disabled = $("#imgsz").disabled = sam;
  setSegmented($("#device"), cfg.device);
  $("#gpu-note").hidden = !(cfg.device === "gpu" && !cuda);
  $("#conf").value = cfg.conf;
  $("#conf-value").textContent = (+cfg.conf).toFixed(2);
  $("#iou").value = cfg.iou;
  $("#iou-value").textContent = (+cfg.iou).toFixed(2);
  $("#imgsz").value = cfg.imgsz;
  $("#alarm").value = cfg.alarm;
  renderClasses();
}

function renderClasses() {
  $("#classes").innerHTML = cfg.classes.map((c, i) => `
    <div class="class-row" data-i="${i}">
      <span class="handle" title="Drag to reorder">&#x22EE;&#x22EE;</span>
      <input type="color" value="${c.color}" data-key="color" title="Box color">
      <input type="text" value="${esc(c.name)}" data-key="name" placeholder="e.g. fallen person" maxlength="40">
      <button class="icon remove" title="Remove class" ${cfg.classes.length === 1 ? "disabled" : ""}>&times;</button>
    </div>`).join("");
  renderChips();
  renderControls();
}

function renderChips() {
  $("#chips").innerHTML = cfg.classes.filter((c) => c.name.trim()).map((c) =>
    `<button class="chip" style="--c:${c.color}" title="Insert into alarm">${esc(c.name.trim())}</button>`).join("");
}

function insertIntoAlarm(text) {
  const el = $("#alarm");
  const start = el.selectionStart ?? el.value.length, end = el.selectionEnd ?? start;
  const before = el.value.slice(0, start), after = el.value.slice(end);
  const insert = (before && !/[\s(]$/.test(before) ? " " : "") + text + (after && !/^[\s)]/.test(after) ? " " : "");
  el.value = before + insert + after;
  el.focus();
  el.selectionStart = el.selectionEnd = start + insert.length;
  el.dispatchEvent(new Event("input"));
}

$("#model").onchange = (e) => {
  cfg.model = e.target.value;
  cfg.variant = cfg.model === "sam" ? "default" : "s";
  renderSettings();
};
$("#title").oninput = (e) => { cfg.title = e.target.value; renderControls(); };
$("#batch").onchange = (e) => { cfg.batch = e.target.checked; renderControls(); };
$("#choose-folder").onclick = async () => {
  const button = $("#choose-folder");
  button.disabled = true;
  button.textContent = "Waiting for dialog…";  // the native dialog opens on this computer, maybe behind the browser
  try {
    const r = await api("/api/pick-folder", { method: "POST" });
    if (r.folder) select(() => {
      folder = r.folder;
      folderVideos = r.videos;
      const n = r.videos.length;
      $("#folder-info").textContent = `${n ? `${n} video${n === 1 ? "" : "s"} found` : "No videos found"} · ${folder}`;
      $("#folder-info").title = r.videos.join("\n");
    });
  } catch (e) {
    toast(e.message, true);
  }
  button.textContent = "Choose folder…";
  renderControls();
};
$("#variant").onchange = (e) => { cfg.variant = e.target.value; renderControls(); };
$("#device").onclick = (e) => {
  const b = e.target.closest("button");
  if (b) { cfg.device = b.dataset.value; renderSettings(); }
};
$("#iou").oninput = (e) => {
  cfg.iou = +e.target.value;
  $("#iou-value").textContent = cfg.iou.toFixed(2);
  renderControls();
};
$("#conf").oninput = (e) => {
  cfg.conf = +e.target.value;
  $("#conf-value").textContent = cfg.conf.toFixed(2);
  renderControls();
};
$("#imgsz").onchange = (e) => { cfg.imgsz = +e.target.value; renderControls(); };
$("#alarm").oninput = (e) => { cfg.alarm = e.target.value; $("#alarm-error").textContent = ""; renderControls(); };
$("#classes").oninput = (e) => {
  cfg.classes[e.target.closest(".class-row").dataset.i][e.target.dataset.key] = e.target.value;
  renderChips();
  renderControls();
};
$("#classes").onclick = (e) => {
  if (!e.target.closest(".remove")) return;
  cfg.classes.splice(e.target.closest(".class-row").dataset.i, 1);
  renderClasses();
};
// Drag & drop reordering: only the handle starts a drag, so the inputs stay editable.
let dragFrom = null;
$("#classes").onpointerdown = (e) => {
  const row = e.target.closest(".class-row");
  if (row) row.draggable = !!e.target.closest(".handle") && !busy();
};
$("#classes").ondragstart = (e) => {
  dragFrom = +e.target.closest(".class-row").dataset.i;
  e.target.classList.add("dragging");
  e.dataTransfer.effectAllowed = "move";
};
$("#classes").ondragover = (e) => {
  const row = e.target.closest(".class-row");
  if (dragFrom === null || !row) return;
  e.preventDefault();
  $$(".class-row").forEach((r) => {  // line above when moving up, below when moving down
    r.classList.toggle("over-up", r === row && +r.dataset.i < dragFrom);
    r.classList.toggle("over-down", r === row && +r.dataset.i > dragFrom);
  });
};
$("#classes").ondrop = (e) => {
  const row = e.target.closest(".class-row");
  if (dragFrom === null || !row) return;
  e.preventDefault();
  cfg.classes.splice(+row.dataset.i, 0, ...cfg.classes.splice(dragFrom, 1));
  dragFrom = null;
  renderClasses();
};
$("#classes").ondragend = () => { dragFrom = null; renderClasses(); };
$("#add-class").onclick = () => {
  cfg.classes.push({ name: "", color: PALETTE[cfg.classes.length % PALETTE.length] });
  renderClasses();
  $("#classes .class-row:last-child input[type=text]").focus();
};
$("#chips").onclick = (e) => {
  const chip = e.target.closest(".chip");
  if (chip) insertIntoAlarm(chip.textContent);
};
$("#save").onclick = async () => {
  try {
    saved = await api("/api/config", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(cfg) });
    cfg = structuredClone(saved);
    renderSettings();
    renderSummary();
    renderTitle();
    renderBatchOption();
    toast("Saved");
  } catch (e) {
    if (e.field === "alarm") $("#alarm-error").textContent = e.message;
    else toast(e.message, true);
  }
};

// ---------- Init ----------
(async () => {
  const s = await api("/api/state");
  ({ models, cuda } = s);
  samAvailable = s.sam_available;
  saved = s.config;
  cfg = structuredClone(saved);
  renderSettings();
  renderSummary();
  renderBatchOption();
  renderStatus(await api("/api/status"));
  if (busy()) watchJob();
  loadSamples();
  loadCameras();
})();
