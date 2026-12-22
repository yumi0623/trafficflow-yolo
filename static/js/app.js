/* TrafficFlow-YOLO Web 控制台前端逻辑（原生 JS，无外部依赖） */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const CLASS_CN = { car: "轿车", truck: "卡车", bus: "公交车", motorcycle: "摩托车" };

  const state = {
    jobId: null,
    meta: null,
    frameImg: null,
    line: { start: [0, 0], end: [0, 0] },
    lanes: 6,
    model: "yolo11s",
    imgsz: 1280,
    tracker: "botsort.yaml",
    legal: "both",
    conf: 0.25,
    speed: { enabled: true, mode: "linear", road_width_m: 18, preset: null },
    drag: null,
    pollTimer: null,
    running: false,
  };

  let toastTimer = null;
  function toast(msg, isError) {
    const el = $("toast");
    el.textContent = msg;
    el.className = "toast" + (isError ? " error" : "");
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), isError ? 5200 : 2800);
  }

  function setView(name) {
    ["setupView", "runningView", "resultView"].forEach((id) => {
      $(id).classList.toggle("hidden", id !== name + "View");
    });
  }

  // ------------------------------------------------------------ 视频加载
  async function loadDemo() {
    try {
      toast("正在加载示例视频…");
      const resp = await fetch("/api/demo", { method: "POST" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "加载示例失败");
      await loadJob(data);
      toast("示例视频已加载，可直接点击「开始分析」");
    } catch (err) {
      toast(err.message || "加载示例失败", true);
    }
  }

  async function uploadFile(file) {
    if (!file) return;
    const dropText = $("dropText");
    dropText.innerHTML = "正在上传并解析视频…";
    const form = new FormData();
    form.append("video", file);
    try {
      const resp = await fetch("/api/upload", { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "上传失败");
      await loadJob(data);
      toast("视频已加载，请标定计数线后开始分析");
    } catch (err) {
      toast(err.message || "上传失败", true);
    } finally {
      dropText.innerHTML = "或将视频拖拽到此处<br><small>支持 mp4 / avi / mov / mkv / webm，≤ 300MB</small>";
      $("fileInput").value = "";
    }
  }

  function applyDefaults(d) {
    if (!d) return;
    if (d.line) {
      state.line = {
        start: [Number(d.line.start[0]), Number(d.line.start[1])],
        end: [Number(d.line.end[0]), Number(d.line.end[1])],
      };
    }
    state.lanes = Number(d.lanes || 5);
    state.conf = Number(d.conf ?? 0.25);
    state.model = d.model || "yolo11s";
    state.imgsz = Number(d.imgsz || (state.model === "yolo11n" ? 640 : 1280));
    state.tracker = d.tracker || "botsort.yaml";
    state.legal = d.legal_direction || "both";
    const sp = d.speed || {};
    state.speed.enabled = sp.enabled !== false;
    state.speed.road_width_m = Number(sp.road_width_m || 18);
    if (sp.mode === "homography" && sp.src_points && sp.src_points.length >= 4) {
      state.speed.mode = "homography";
      state.speed.preset = { src_points: sp.src_points, dst_points: sp.dst_points };
    } else {
      state.speed.mode = "linear";
      state.speed.preset = null;
    }

    $("confRange").value = state.conf;
    $("confValue").textContent = state.conf.toFixed(2);
    $("lanesSelect").value = String(state.lanes);
    $("trackerSelect").value = state.tracker;
    $("directionSelect").value = state.legal;
    $("speedToggle").checked = state.speed.enabled;
    $("roadWidthRange").value = state.speed.road_width_m;
    $("roadWidthValue").textContent = Number(state.speed.road_width_m).toFixed(1);
    document.querySelectorAll("#modelSeg button").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.model === state.model);
    });
    updateSpeedUI();
  }

  function updateSpeedUI() {
    const enabled = $("speedToggle").checked;
    const hasPreset = enabled && state.speed.mode === "homography" && state.speed.preset;
    $("roadWidthField").classList.toggle("hidden", !enabled || !!hasPreset);
    if (!enabled) {
      $("speedModeHint").textContent = "已关闭车速估计";
    } else if (hasPreset) {
      $("speedModeHint").textContent = "示例视频已配置单应性标定（18m × 10m 地面区域）";
    } else {
      $("speedModeHint").textContent = "按计数线像素比例尺换算（道路宽度 ÷ 计数线像素长度）";
    }
  }

  function renderMeta(meta) {
    const items = [
      ["分辨率", `${meta.width} × ${meta.height}`],
      ["帧率", `${Number(meta.fps).toFixed(2)} FPS`],
      ["时长", `${Number(meta.duration_s || 0).toFixed(1)} s`],
      ["总帧数", `${meta.frames || "—"}`],
    ];
    const box = $("videoMeta");
    box.innerHTML = items
      .map((it) => `<div class="meta-item"><span>${it[0]}</span><strong>${it[1]}</strong></div>`)
      .join("");
    box.classList.remove("hidden");
  }

  async function loadJob(payload) {
    stopPolling();
    state.jobId = payload.job_id;
    state.meta = payload.meta;
    state.frameImg = null;
    state.running = false;
    applyDefaults(payload.defaults);
    renderMeta(payload.meta);
    $("fileName").textContent = "已加载：" + (payload.filename || "video");
    $("fileName").classList.remove("hidden");
    $("emptyState").classList.add("hidden");
    $("editCanvas").classList.remove("hidden");
    $("startBtn").disabled = true;
    setView("setup");

    const img = new Image();
    img.onload = () => {
      state.frameImg = img;
      drawCanvas();
      $("startBtn").disabled = false;
    };
    img.onerror = () => toast("首帧画面加载失败", true);
    img.src = payload.frame_url + "?t=" + Date.now();
  }

  function resetToSetup() {
    stopPolling();
    state.jobId = null;
    state.meta = null;
    state.frameImg = null;
    state.running = false;
    $("editCanvas").classList.add("hidden");
    $("emptyState").classList.remove("hidden");
    $("videoMeta").classList.add("hidden");
    $("fileName").classList.add("hidden");
    $("startBtn").disabled = true;
    $("fileInput").value = "";
    setView("setup");
  }

  // ------------------------------------------------------------ Canvas 标定
  function canvasScale() {
    if (!state.meta) return 1;
    return Math.max(state.meta.width, state.meta.height) / 1280;
  }

  function drawCanvas() {
    const canvas = $("editCanvas");
    const meta = state.meta;
    if (!meta || !state.frameImg || canvas.classList.contains("hidden")) return;
    if (canvas.width !== meta.width) canvas.width = meta.width;
    if (canvas.height !== meta.height) canvas.height = meta.height;
    const ctx = canvas.getContext("2d");
    const s = canvasScale();
    const W = meta.width, H = meta.height;

    ctx.clearRect(0, 0, W, H);
    ctx.drawImage(state.frameImg, 0, 0, W, H);

    // 顶部提示条
    ctx.save();
    ctx.fillStyle = "rgba(7, 13, 25, 0.78)";
    roundRect(ctx, 16 * s, 14 * s, 300 * s, 34 * s, 9 * s);
    ctx.fill();
    ctx.fillStyle = "#a5f3fc";
    ctx.font = `600 ${14 * s}px "Microsoft YaHei", sans-serif`;
    ctx.textBaseline = "middle";
    ctx.fillText("拖动 A / B 端点调整计数线位置", 28 * s, 31 * s);
    ctx.restore();

    const a = state.line.start, b = state.line.end;
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const len = Math.hypot(dx, dy) || 1;
    const ux = dx / len, uy = dy / len;
    const nx = -uy, ny = ux; // 指向正向（右侧）
    const lanes = Math.max(1, state.lanes);

    // 半透明线带
    ctx.save();
    ctx.strokeStyle = "rgba(2, 8, 23, 0.85)";
    ctx.lineWidth = 8 * s;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(b[0], b[1]);
    ctx.stroke();
    ctx.strokeStyle = "#22d3ee";
    ctx.lineWidth = 4 * s;
    ctx.shadowColor = "rgba(34, 211, 238, 0.9)";
    ctx.shadowBlur = 12 * s;
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(b[0], b[1]);
    ctx.stroke();
    ctx.restore();

    // 车道分隔刻度与编号
    const tick = 13 * s;
    for (let i = 0; i <= lanes; i++) {
      const t = i / lanes;
      const px = a[0] + dx * t, py = a[1] + dy * t;
      ctx.save();
      ctx.strokeStyle = "rgba(2, 8, 23, 0.9)";
      ctx.lineWidth = 6 * s;
      ctx.beginPath();
      ctx.moveTo(px - nx * tick, py - ny * tick);
      ctx.lineTo(px + nx * tick, py + ny * tick);
      ctx.stroke();
      ctx.strokeStyle = "#f8fafc";
      ctx.lineWidth = 2.2 * s;
      ctx.beginPath();
      ctx.moveTo(px - nx * tick, py - ny * tick);
      ctx.lineTo(px + nx * tick, py + ny * tick);
      ctx.stroke();
      ctx.restore();
    }
    for (let i = 0; i < lanes; i++) {
      const t = (i + 0.5) / lanes;
      const px = a[0] + dx * t - nx * 24 * s;
      const py = a[1] + dy * t - ny * 24 * s;
      ctx.save();
      ctx.font = `700 ${13 * s}px "Segoe UI", sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.lineWidth = 4 * s;
      ctx.strokeStyle = "rgba(2, 8, 23, 0.9)";
      ctx.strokeText("L" + (i + 1), px, py);
      ctx.fillStyle = "#fde68a";
      ctx.fillText("L" + (i + 1), px, py);
      ctx.restore();
    }

    // 正向箭头
    const mx = a[0] + dx * 0.5, my = a[1] + dy * 0.5;
    const arrowLen = 40 * s;
    const tipX = mx + nx * arrowLen, tipY = my + ny * arrowLen;
    ctx.save();
    ctx.strokeStyle = "#fbbf24";
    ctx.fillStyle = "#fbbf24";
    ctx.lineWidth = 4 * s;
    ctx.beginPath();
    ctx.moveTo(mx, my);
    ctx.lineTo(tipX, tipY);
    ctx.stroke();
    const ang = Math.atan2(ny, nx);
    const head = 11 * s;
    ctx.beginPath();
    ctx.moveTo(tipX, tipY);
    ctx.lineTo(tipX - head * Math.cos(ang - 0.45), tipY - head * Math.sin(ang - 0.45));
    ctx.lineTo(tipX - head * Math.cos(ang + 0.45), tipY - head * Math.sin(ang + 0.45));
    ctx.closePath();
    ctx.fill();
    ctx.font = `700 ${14 * s}px "Microsoft YaHei", sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const labelX = mx + nx * (arrowLen + 20 * s), labelY = my + ny * (arrowLen + 20 * s);
    ctx.lineWidth = 4 * s;
    ctx.strokeStyle = "rgba(2, 8, 23, 0.92)";
    ctx.strokeText("正向", labelX, labelY);
    ctx.fillStyle = "#fde68a";
    ctx.fillText("正向", labelX, labelY);
    ctx.restore();

    // 端点
    [["A", a], ["B", b]].forEach(([name, p]) => {
      ctx.save();
      ctx.beginPath();
      ctx.arc(p[0], p[1], 11 * s, 0, Math.PI * 2);
      ctx.fillStyle = "#22d3ee";
      ctx.fill();
      ctx.lineWidth = 3 * s;
      ctx.strokeStyle = "#f8fafc";
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(p[0], p[1], 4 * s, 0, Math.PI * 2);
      ctx.fillStyle = "#082f49";
      ctx.fill();
      ctx.font = `800 ${16 * s}px "Segoe UI", sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.lineWidth = 5 * s;
      ctx.strokeStyle = "rgba(2, 8, 23, 0.95)";
      ctx.strokeText(name, p[0], p[1] - 22 * s);
      ctx.fillStyle = "#f8fafc";
      ctx.fillText(name, p[0], p[1] - 22 * s);
      ctx.restore();
    });
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  function canvasPoint(evt) {
    const canvas = $("editCanvas");
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((evt.clientX - rect.left) * canvas.width) / rect.width,
      y: ((evt.clientY - rect.top) * canvas.height) / rect.height,
      cssScale: canvas.width / rect.width,
    };
  }

  function hitEndpoint(pt) {
    const s = canvasScale();
    const hitR = Math.max(16 * s, 20 * pt.cssScale);
    const da = Math.hypot(pt.x - state.line.start[0], pt.y - state.line.start[1]);
    const db = Math.hypot(pt.x - state.line.end[0], pt.y - state.line.end[1]);
    if (da <= hitR && da <= db) return "start";
    if (db <= hitR) return "end";
    return null;
  }

  function bindCanvas() {
    const canvas = $("editCanvas");
    canvas.addEventListener("pointerdown", (evt) => {
      if (!state.meta) return;
      const pt = canvasPoint(evt);
      const hit = hitEndpoint(pt);
      if (!hit) return;
      state.drag = hit;
      canvas.setPointerCapture(evt.pointerId);
      canvas.style.cursor = "grabbing";
      evt.preventDefault();
    });
    canvas.addEventListener("pointermove", (evt) => {
      if (!state.meta) return;
      const pt = canvasPoint(evt);
      if (state.drag) {
        const x = Math.min(Math.max(pt.x, 0), state.meta.width - 1);
        const y = Math.min(Math.max(pt.y, 0), state.meta.height - 1);
        state.line[state.drag] = [Math.round(x), Math.round(y)];
        drawCanvas();
      } else {
        canvas.style.cursor = hitEndpoint(pt) ? "grab" : "crosshair";
      }
    });
    const endDrag = (evt) => {
      if (!state.drag) return;
      state.drag = null;
      try { canvas.releasePointerCapture(evt.pointerId); } catch (e) {}
      canvas.style.cursor = "crosshair";
    };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);
  }

  // ------------------------------------------------------------ 分析流程
  async function startAnalysis() {
    if (!state.jobId || state.running) return;
    const payload = {
      line: state.line,
      lanes: Number($("lanesSelect").value),
      legal_direction: $("directionSelect").value,
      conf: Number($("confRange").value),
      model: state.model,
      imgsz: state.imgsz,
      tracker: $("trackerSelect").value,
      speed: { enabled: $("speedToggle").checked },
    };
    if (payload.speed.enabled) {
      if (state.speed.mode === "homography" && state.speed.preset) {
        payload.speed.mode = "homography";
        payload.speed.src_points = state.speed.preset.src_points;
        payload.speed.dst_points = state.speed.preset.dst_points;
      } else {
        payload.speed.mode = "linear";
        payload.speed.road_width_m = Number($("roadWidthRange").value);
      }
    }
    $("startBtn").disabled = true;
    try {
      const resp = await fetch(`/api/job/${state.jobId}/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "启动失败");
      state.running = true;
      resetRunningUI();
      setView("running");
      $("liveImg").src = `/api/job/${state.jobId}/live?t=${Date.now()}`;
      $("runningSubtitle").textContent = `正在加载模型并处理视频帧…（${state.model.toUpperCase()} · ${payload.tracker}）`;
      startPolling();
    } catch (err) {
      $("startBtn").disabled = false;
      toast(err.message || "启动失败", true);
    }
  }

  function resetRunningUI() {
    $("progressFill").style.width = "0%";
    $("progressText").textContent = "0%";
    ["liveTotal", "liveForward", "liveReverse", "liveActive"].forEach((id) => ($(id).textContent = "0"));
    $("liveFps").textContent = "0";
    $("liveElapsed").textContent = "0s";
  }

  function startPolling() {
    stopPolling();
    pollOnce();
    state.pollTimer = setInterval(pollOnce, 380);
  }
  function stopPolling() {
    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = null;
  }

  async function pollOnce() {
    if (!state.jobId) return;
    try {
      const resp = await fetch(`/api/job/${state.jobId}/status?t=${Date.now()}`);
      if (!resp.ok) return;
      const st = await resp.json();
      updateRunningUI(st);
      if (st.state === "done" || st.state === "stopped") {
        stopPolling();
        state.running = false;
        await fetchResult();
      } else if (st.state === "error") {
        stopPolling();
        state.running = false;
        toast("分析失败：" + (st.error || "未知错误"), true);
        $("startBtn").disabled = false;
        setView("setup");
      }
    } catch (err) {
      /* 网络瞬时错误忽略，下一轮重试 */
    }
  }

  function updateRunningUI(st) {
    const info = st.info || {};
    const progress = Math.max(0, Math.min(1, Number(st.progress || 0)));
    $("progressFill").style.width = (progress * 100).toFixed(1) + "%";
    $("progressText").textContent = Math.round(progress * 100) + "%";
    const c = info.counts || {};
    $("liveTotal").textContent = c.total ?? 0;
    $("liveForward").textContent = c.forward ?? 0;
    $("liveReverse").textContent = c.reverse ?? 0;
    $("liveActive").textContent = info.active ?? 0;
    $("liveFps").textContent = (info.fps ?? 0).toFixed ? Number(info.fps ?? 0).toFixed(1) : (info.fps ?? 0);
    $("liveElapsed").textContent = Number(info.elapsed_s ?? 0).toFixed(1) + "s";
    const total = info.total_frames || (state.meta && state.meta.frames) || 0;
    const frame = info.frame ?? 0;
    let sub = `已处理 ${frame} / ${total || "?"} 帧 · 模型 ${state.model.toUpperCase()} · 跟踪器 ${$("trackerSelect").value}`;
    if ((c.wrong_way || 0) > 0) sub += ` · 异常方向 ${c.wrong_way} 起`;
    $("runningSubtitle").textContent = sub;
  }

  async function fetchResult() {
    try {
      const resp = await fetch(`/api/job/${state.jobId}/result?t=${Date.now()}`);
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "获取结果失败");
      renderResult(data);
    } catch (err) {
      toast(err.message || "获取结果失败", true);
      setView("setup");
      $("startBtn").disabled = false;
    }
  }

  function statCard(label, value, unit, sub, accent) {
    return `<div class="stat-card" style="--accent:${accent}">
      <div class="stat-label">${label}</div>
      <div class="stat-value">${value}<small>${unit || ""}</small></div>
      <div class="stat-sub">${sub || ""}</div>
    </div>`;
  }

  function escapeHtml(text) {
    return String(text == null ? "" : text)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderResult(data) {
    const s = data.summary || {};
    const counts = s.counts || {};
    const speed = s.speed || {};
    const flow = s.flow || {};
    const scene = s.scene || {};
    const proc = s.processing || {};
    const video = s.video || {};
    const model = s.model || {};
    const ts = Date.now();

    $("resultSubtitle").textContent =
      `视频 ${video.width}×${video.height} · ${Number(video.fps).toFixed(2)} FPS · 处理 ${proc.frames_processed || 0} 帧 · ` +
      `模型 ${model.model || "—"}（imgsz ${model.imgsz || "—"}）· 跟踪器 ${model.tracker || "—"} · 设备 ${model.device || "—"}`;

    $("dlVideo").href = data.video_url;
    $("dlVideo").setAttribute("download", "annotated.mp4");
    $("dlCsv").href = data.csv_url;
    $("dlJson").href = data.summary_url;

    const v = $("resultVideo");
    v.src = data.video_url + "?t=" + ts;
    v.load();

    // 统计卡片
    const level = scene.congestion_level || "—";
    const levelClass = level === "畅通" ? "pill-green" : level === "缓行" ? "pill-amber" : "pill-red";
    const levelColor = level === "畅通" ? "#34d399" : level === "缓行" ? "#fbbf24" : "#f87171";
    const byClass = counts.by_class || {};
    const classParts = Object.keys(byClass)
      .sort((a, b) => byClass[b] - byClass[a])
      .map((k) => `${CLASS_CN[k] || k} ${byClass[k]}`);
    const maxBin = Math.max(0, ...(flow.series || []).map((x) => x.count));
    const legalLabel = { both: "双向计数", reverse: "仅反向（驶离）", forward: "仅正向（驶近）" }[
      (s.line && s.line.legal_direction) || "both"
    ] || "双向计数";
    const wrong = counts.wrong_way || 0;
    const cards = [
      statCard(
        "有效过车数",
        counts.total ?? 0,
        "辆",
        `全部越线事件 ${counts.all_events ?? counts.total ?? 0} 起` + (wrong ? ` · <span style="color:#fca5a5">异常方向 ${wrong} 起</span>` : " · 无异常方向"),
        "#22d3ee"
      ),
      statCard(
        "方向分布（驶近 / 驶离）",
        `${counts.forward ?? 0} / ${counts.reverse ?? 0}`,
        "辆",
        `有效行驶方向：${legalLabel}`,
        "#fb923c"
      ),
      statCard(
        "峰值流量（折算）",
        flow.peak_per_min ?? 0,
        "辆/分钟",
        `按 ${flow.bin_sec ?? 1}s 时间窗折算 · 单窗最大 ${maxBin} 辆`,
        "#3b82f6"
      ),
      statCard(
        "平均车速",
        speed.mean_kmh ?? 0,
        "km/h",
        `中位数 ${speed.median_kmh ?? 0} · P90 ${speed.p90_kmh ?? 0} · 样本 ${speed.samples ?? 0} 辆`,
        "#34d399"
      ),
      statCard(
        "平均在场车辆",
        scene.avg_active ?? 0,
        "辆",
        `最大同时在场 ${scene.max_active ?? 0} 辆 · 评估容量 ${scene.capacity ?? 0} 辆`,
        "#a78bfa"
      ),
      statCard(
        "拥堵指数",
        scene.congestion_index ?? 0,
        `<span class="pill ${levelClass}">${level}</span>`,
        `密度得分 ${scene.density_score ?? 0} · 速度得分 ${scene.speed_score ?? 0}`,
        levelColor
      ),
      statCard(
        "处理性能",
        proc.avg_fps ?? 0,
        "FPS",
        `${video.width}×${video.height} · 耗时 ${proc.elapsed_s ?? 0}s（含初始化 ${proc.total_elapsed_s ?? proc.elapsed_s ?? 0}s）`,
        "#22d3ee"
      ),
      statCard(
        "车型分布",
        classParts[0] ? classParts[0].split(" ")[1] : 0,
        "辆" + (classParts[0] ? " " + classParts[0].split(" ")[0] : ""),
        classParts.join(" · ") || "无越线事件",
        "#f59e0b"
      ),
    ];
    $("statGrid").innerHTML = cards.join("");

    // 图表
    const chartDefs = [
      ["flow", "流量时序变化"],
      ["class", "车型分布"],
      ["lane", "分车道流量分布"],
      ["speed", "越线车速分布"],
    ];
    $("chartsGrid").innerHTML = chartDefs
      .map(
        ([key, title]) =>
          `<div class="chart-item"><img src="${data.charts[key]}?t=${ts}" alt="${title}" loading="lazy"></div>`
      )
      .join("");

    // 事件表
    const rows = data.events || [];
    const show = rows.slice(0, 200);
    $("eventsHint").textContent =
      `共 ${rows.length} 条越线事件` + (rows.length > show.length ? `，显示前 ${show.length} 条，完整明细请下载 CSV` : "");
    $("eventsBody").innerHTML = show
      .map((r) => {
        const wrongWay = String(r.is_wrong_way) === "1";
        const dirCls = r.direction === "forward" ? "tag-dir-fwd" : "tag-dir-rev";
        const spd = r.speed_kmh === "" || r.speed_kmh == null ? "—" : Number(r.speed_kmh).toFixed(1);
        return `<tr>
          <td>#${escapeHtml(r.event_id)}</td>
          <td>${Number(r.time_s).toFixed(2)}</td>
          <td>车道 ${escapeHtml(r.lane)}</td>
          <td>${CLASS_CN[r.class] || escapeHtml(r.class)}</td>
          <td><span class="tag ${dirCls}">${escapeHtml(r.direction_label)}</span></td>
          <td>${spd}</td>
          <td>(${Math.round(Number(r.x))}, ${Math.round(Number(r.y))})</td>
          <td>${wrongWay ? '<span class="tag tag-warn">异常方向</span>' : '<span class="tag tag-ok">正常</span>'}</td>
        </tr>`;
      })
      .join("");
    if (!show.length) {
      $("eventsBody").innerHTML = '<tr><td colspan="8" style="text-align:center;color:#93a3ba;padding:22px">暂无越线事件</td></tr>';
    }

    setView("result");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  // ------------------------------------------------------------ 事件绑定
  function init() {
    // 视频来源
    $("uploadBtn").addEventListener("click", () => $("fileInput").click());
    $("fileInput").addEventListener("change", (e) => uploadFile(e.target.files[0]));
    $("demoBtn").addEventListener("click", loadDemo);
    $("emptyDemoBtn").addEventListener("click", loadDemo);
    $("dropZone").addEventListener("click", () => $("fileInput").click());
    ["dragenter", "dragover"].forEach((ev) =>
      $("dropZone").addEventListener(ev, (e) => {
        e.preventDefault();
        $("dropZone").classList.add("dragover");
      })
    );
    ["dragleave", "drop"].forEach((ev) =>
      $("dropZone").addEventListener(ev, (e) => {
        e.preventDefault();
        $("dropZone").classList.remove("dragover");
      })
    );
    $("dropZone").addEventListener("drop", (e) => {
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files.length) uploadFile(files[0]);
    });

    // 参数控件
    document.querySelectorAll("#modelSeg button").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#modelSeg button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.model = btn.dataset.model;
        state.imgsz = Number(btn.dataset.imgsz);
      });
    });
    $("confRange").addEventListener("input", (e) => {
      $("confValue").textContent = Number(e.target.value).toFixed(2);
    });
    $("lanesSelect").addEventListener("change", (e) => {
      state.lanes = Number(e.target.value);
      drawCanvas();
    });
    $("roadWidthRange").addEventListener("input", (e) => {
      $("roadWidthValue").textContent = Number(e.target.value).toFixed(1);
    });
    $("speedToggle").addEventListener("change", updateSpeedUI);

    // 操作按钮
    $("startBtn").addEventListener("click", startAnalysis);
    $("resetBtn").addEventListener("click", resetToSetup);
    $("againBtn").addEventListener("click", () => {
      setView("setup");
      $("startBtn").disabled = false;
      drawCanvas();
    });
    $("stopBtn").addEventListener("click", async () => {
      if (!state.jobId) return;
      toast("正在停止分析…");
      try {
        await fetch(`/api/job/${state.jobId}/stop`, { method: "POST" });
      } catch (err) {}
    });

    bindCanvas();

    // 环境信息徽标
    fetch("/api/health")
      .then((r) => r.json())
      .then((h) => {
        if (h && h.gpu) {
          const span = document.createElement("span");
          span.className = "badge";
          span.textContent = h.gpu;
          document.querySelector(".topbar-badges").prepend(span);
        }
      })
      .catch(() => {});
  }

  document.addEventListener("DOMContentLoaded", init);
})();
