(() => {
  const state = {
    machines: new Map(),
    history: new Map(),
    alerts: [],
    webhookDeliveries: [],
    sensorMetadata: {},
    modelMetrics: {},
    threshold: 0.70,
    streamPaused: false,
    selectedMachineId: "M-101",
    selectedMetric: "failure_probability",
    eventSource: null,
  };

  const els = {
    streamPill: document.getElementById("streamStatusPill"),
    streamText: document.getElementById("streamStatusText"),
    modelBadge: document.getElementById("modelBadge"),
    thresholdSlider: document.getElementById("thresholdSlider"),
    thresholdDisplay: document.getElementById("thresholdDisplay"),
    toggleStreamBtn: document.getElementById("toggleStreamBtn"),
    kpiFleetHealth: document.getElementById("kpiFleetHealth"),
    kpiFleetSub: document.getElementById("kpiFleetSub"),
    kpiMaxRisk: document.getElementById("kpiMaxRisk"),
    kpiMaxRiskMachine: document.getElementById("kpiMaxRiskMachine"),
    kpiOpenAlerts: document.getElementById("kpiOpenAlerts"),
    kpiTotalAlerts: document.getElementById("kpiTotalAlerts"),
    kpiAvgDrift: document.getElementById("kpiAvgDrift"),
    kpiWebhooks: document.getElementById("kpiWebhooks"),
    fleetGrid: document.getElementById("fleetGrid"),
    chartMachineSelect: document.getElementById("chartMachineSelect"),
    chartMetricSelect: document.getElementById("chartMetricSelect"),
    chartCaption: document.getElementById("chartCaption"),
    telemetryChart: document.getElementById("telemetryChart"),
    alertsTableBody: document.getElementById("alertsTableBody"),
    webhookList: document.getElementById("webhookList"),
    modelMetricsView: document.getElementById("modelMetricsView"),
    liveAlertBanner: document.getElementById("liveAlertBanner"),
  };

  const timeFormatter = new Intl.DateTimeFormat(undefined, {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });

  function formatTime(iso) {
    try {
      return timeFormatter.format(new Date(iso));
    } catch {
      return iso;
    }
  }

  function createEl(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function probabilityColor(prob) {
    if (prob >= state.threshold) return "var(--critical)";
    if (prob >= Math.max(0.4, state.threshold - 0.2)) return "var(--warning)";
    return "var(--healthy)";
  }

  async function init() {
    bindControls();
    await loadSnapshot();
    connectSse();
    window.addEventListener("resize", drawChart);
  }

  function bindControls() {
    els.thresholdSlider.addEventListener("input", (e) => {
      els.thresholdDisplay.textContent = Number(e.target.value).toFixed(2);
    });

    els.thresholdSlider.addEventListener("change", async (e) => {
      const value = Number(e.target.value);
      const res = await fetch("/api/config/threshold", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ threshold: value }),
      });
      if (res.ok) {
        const data = await res.json();
        state.threshold = data.alert_threshold;
        renderAll();
      }
    });

    els.toggleStreamBtn.addEventListener("click", async () => {
      const res = await fetch("/api/stream/toggle", { method: "POST" });
      if (res.ok) {
        const data = await res.json();
        state.streamPaused = Boolean(data.stream_paused);
        updateStreamIndicator();
      }
    });

    els.chartMachineSelect.addEventListener("change", (e) => {
      state.selectedMachineId = e.target.value;
      drawChart();
    });

    els.chartMetricSelect.addEventListener("change", (e) => {
      state.selectedMetric = e.target.value;
      drawChart();
    });

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const targetId = btn.getAttribute("data-tab");
        document.querySelectorAll(".tab-btn").forEach((b) => {
          b.classList.remove("active");
          b.setAttribute("aria-selected", "false");
        });
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        btn.setAttribute("aria-selected", "true");
        document.getElementById(targetId).classList.add("active");
      });
    });
  }

  async function loadSnapshot() {
    const res = await fetch("/api/snapshot");
    if (!res.ok) return;
    const snap = await res.json();

    state.sensorMetadata = snap.sensor_metadata || {};
    state.modelMetrics = snap.model_metrics || {};
    state.threshold = snap.config?.alert_threshold ?? 0.70;
    state.streamPaused = Boolean(snap.config?.stream_paused);
    state.alerts = snap.alerts || [];
    state.webhookDeliveries = snap.webhook_deliveries || [];

    els.thresholdSlider.value = state.threshold.toFixed(2);
    els.thresholdDisplay.textContent = state.threshold.toFixed(2);

    const modelName = snap.config?.model_name || "Classifier";
    const selectedEval = state.modelMetrics?.evaluations?.[modelName];
    const aucText = selectedEval ? ` · PR-AUC ${selectedEval.pr_auc} · ROC-AUC ${selectedEval.roc_auc}` : "";
    els.modelBadge.textContent = `${modelName}${aucText}`;

    state.machines.clear();
    (snap.machines || []).forEach((m) => state.machines.set(m.machine_id, m));

    state.history.clear();
    Object.entries(snap.history || {}).forEach(([mid, list]) => {
      state.history.set(mid, list);
    });

    populateMachineSelect();
    updateStreamIndicator();
    renderModelMetrics();
    renderAll();
  }

  function populateMachineSelect() {
    const current = state.selectedMachineId;
    els.chartMachineSelect.replaceChildren();
    const ids = Array.from(state.machines.keys()).sort();
    ids.forEach((id) => {
      const m = state.machines.get(id);
      const opt = createEl("option", "", `${id} — ${m.machine_name}`);
      opt.value = id;
      els.chartMachineSelect.appendChild(opt);
    });
    if (ids.includes(current)) {
      els.chartMachineSelect.value = current;
    } else if (ids.length > 0) {
      state.selectedMachineId = ids[0];
      els.chartMachineSelect.value = ids[0];
    }
  }

  function connectSse() {
    if (state.eventSource) state.eventSource.close();
    const es = new EventSource("/api/stream");
    state.eventSource = es;

    es.addEventListener("connected", () => {
      updateStreamIndicator();
    });

    es.addEventListener("telemetry", async (evt) => {
      const data = JSON.parse(evt.data);
      if (typeof data.threshold === "number") {
        state.threshold = data.threshold;
        els.thresholdSlider.value = state.threshold.toFixed(2);
        els.thresholdDisplay.textContent = state.threshold.toFixed(2);
      }
      if (typeof data.stream_paused === "boolean") {
        state.streamPaused = data.stream_paused;
        updateStreamIndicator();
      }
      if (data.prediction) {
        applyPredictionUpdate(data.prediction);
      }
      if (data.alert) {
        state.alerts.unshift(data.alert);
        state.alerts = state.alerts.slice(0, 40);
        els.liveAlertBanner.textContent = `Alert: ${data.alert.message}`;
        await refreshWebhookDeliveries();
      }
      renderAll();
    });

    es.onerror = () => {
      els.streamText.textContent = "RECONNECTING";
    };
  }

  function applyPredictionUpdate(pred) {
    state.machines.set(pred.machine_id, pred);
    const list = state.history.get(pred.machine_id) || [];
    list.push({
      timestamp: pred.timestamp,
      failure_probability: pred.failure_probability,
      drift_score: pred.drift_score,
      ...pred.sensors,
    });
    if (list.length > 60) list.shift();
    state.history.set(pred.machine_id, list);
  }

  async function refreshWebhookDeliveries() {
    const res = await fetch("/api/alerts/webhook-deliveries?limit=20");
    if (res.ok) {
      state.webhookDeliveries = await res.json();
    }
  }

  function updateStreamIndicator() {
    els.streamPill.classList.remove("live", "paused");
    if (state.streamPaused) {
      els.streamPill.classList.add("paused");
      els.streamText.textContent = "PAUSED";
      els.toggleStreamBtn.textContent = "Resume Stream";
    } else {
      els.streamPill.classList.add("live");
      els.streamText.textContent = "LIVE STREAM";
      els.toggleStreamBtn.textContent = "Pause Stream";
    }
  }

  function renderAll() {
    renderKpis();
    renderFleet();
    renderAlerts();
    renderWebhooks();
    drawChart();
  }

  function renderKpis() {
    const list = Array.from(state.machines.values());
    const healthyCount = list.filter((m) => m.status === "HEALTHY").length;
    const warnCount = list.filter((m) => m.status === "WARNING").length;
    const critCount = list.filter((m) => m.status === "CRITICAL").length;

    els.kpiFleetHealth.textContent = `${healthyCount} / ${list.length}`;
    els.kpiFleetSub.textContent = `${warnCount} warning · ${critCount} critical`;

    let maxProb = 0;
    let maxMachine = "--";
    let driftSum = 0;
    list.forEach((m) => {
      driftSum += m.drift_score || 0;
      if (m.failure_probability >= maxProb) {
        maxProb = m.failure_probability;
        maxMachine = `${m.machine_id} (${m.machine_name})`;
      }
    });

    els.kpiMaxRisk.textContent = `${(maxProb * 100).toFixed(1)}%`;
    els.kpiMaxRisk.style.color = probabilityColor(maxProb);
    els.kpiMaxRiskMachine.textContent = maxMachine;

    const openCount = state.alerts.filter((a) => a.status === "OPEN").length;
    els.kpiOpenAlerts.textContent = String(openCount);
    els.kpiOpenAlerts.style.color = openCount > 0 ? "var(--critical)" : "var(--healthy)";
    els.kpiTotalAlerts.textContent = `${state.alerts.length} recent alerts`;

    const avgDrift = list.length ? driftSum / list.length : 0;
    els.kpiAvgDrift.textContent = `${avgDrift.toFixed(2)}σ`;
    els.kpiWebhooks.textContent = String(state.webhookDeliveries.length);
  }

  function renderFleet() {
    const ids = Array.from(state.machines.keys()).sort();
    els.fleetGrid.replaceChildren();

    ids.forEach((id) => {
      const m = state.machines.get(id);
      const card = createEl("article", `machine-card status-${m.status}`);

      const head = createEl("div", "machine-head");
      const titleBox = createEl("div");
      titleBox.appendChild(createEl("div", "machine-id", `${m.machine_id} · mode: ${m.fault_mode}`));
      titleBox.appendChild(createEl("h3", "machine-name", m.machine_name));
      titleBox.appendChild(createEl("div", "machine-loc", `${m.location} · ${formatTime(m.timestamp)}`));
      head.appendChild(titleBox);
      head.appendChild(createEl("span", `status-badge ${m.status}`, m.status));
      card.appendChild(head);

      const probBlock = createEl("div", "prob-block");
      const probRow = createEl("div", "prob-row");
      probRow.appendChild(createEl("span", "", "24h Failure Probability"));
      const probNum = createEl("span", "prob-number", `${(m.failure_probability * 100).toFixed(1)}%`);
      probNum.style.color = probabilityColor(m.failure_probability);
      probRow.appendChild(probNum);
      probBlock.appendChild(probRow);

      const track = createEl("div", "prob-track");
      const fill = createEl("div", "prob-fill");
      fill.style.width = `${Math.min(100, Math.max(2, m.failure_probability * 100))}%`;
      fill.style.backgroundColor = probabilityColor(m.failure_probability);
      const marker = createEl("div", "prob-threshold-marker");
      marker.style.left = `${state.threshold * 100}%`;
      marker.title = `Alert threshold: ${(state.threshold * 100).toFixed(0)}%`;
      track.appendChild(fill);
      track.appendChild(marker);
      probBlock.appendChild(track);
      card.appendChild(probBlock);

      const sensorGrid = createEl("div", "sensor-mini-grid");
      Object.entries(m.sensors || {}).forEach(([key, val]) => {
        const meta = state.sensorMetadata[key] || { label: key, unit: "" };
        const isDrifted = (m.drifted_sensors || []).includes(key);
        const isImputed = (m.imputed_sensors || []).includes(key);
        const cell = createEl("div", `sensor-cell${isDrifted ? " drifted" : ""}${isImputed ? " imputed" : ""}`);

        const labelWrap = createEl("span", "sensor-label", meta.label);
        if (isImputed) labelWrap.appendChild(createEl("span", "tag-mini tag-imputed", "IMP"));
        if (isDrifted) labelWrap.appendChild(createEl("span", "tag-mini tag-drift", "DRIFT"));

        cell.appendChild(labelWrap);
        cell.appendChild(createEl("span", "sensor-val", `${val} ${meta.unit}`));
        sensorGrid.appendChild(cell);
      });
      card.appendChild(sensorGrid);

      const driversText = (m.top_drivers || [])
        .slice(0, 2)
        .map((d) => `${d.label} (${d.z_score}σ)`)
        .join(" · ");
      card.appendChild(createEl("div", "drivers-line", `Drivers: ${driversText || "Nominal"} · Drift: ${m.drift_score}σ`));

      const actions = createEl("div", "card-actions");
      actions.appendChild(makeFaultButton(m.machine_id, "degradation", "Simulate Failure", "btn btn-xs btn-danger"));
      actions.appendChild(makeFaultButton(m.machine_id, "drift", "Inject Drift", "btn btn-xs btn-warn"));
      actions.appendChild(makeFaultButton(m.machine_id, "missing_sensors", "Drop Sensors", "btn btn-xs"));
      actions.appendChild(makeFaultButton(m.machine_id, "healthy", "Reset", "btn btn-xs"));
      card.appendChild(actions);

      els.fleetGrid.appendChild(card);
    });
  }

  function makeFaultButton(machineId, mode, label, cls) {
    const btn = createEl("button", cls, label);
    btn.type = "button";
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      try {
        const res = await fetch(`/api/machines/${encodeURIComponent(machineId)}/inject-fault`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mode }),
        });
        if (res.ok) {
          const data = await res.json();
          if (data.prediction) applyPredictionUpdate(data.prediction);
          if (data.alert) {
            state.alerts.unshift(data.alert);
            await refreshWebhookDeliveries();
          }
          renderAll();
        }
      } finally {
        btn.disabled = false;
      }
    });
    return btn;
  }

  function renderAlerts() {
    els.alertsTableBody.replaceChildren();
    if (!state.alerts.length) {
      const tr = createEl("tr");
      const td = createEl("td", "empty-cell", 'No alerts triggered yet. Click "Simulate Failure" on a machine card to test.');
      td.colSpan = 8;
      tr.appendChild(td);
      els.alertsTableBody.appendChild(tr);
      return;
    }

    state.alerts.forEach((a) => {
      const tr = createEl("tr");
      tr.appendChild(createEl("td", "", formatTime(a.timestamp)));
      tr.appendChild(createEl("td", "", `${a.machine_id} (${a.machine_name})`));
      tr.appendChild(createEl("td", "", `${(a.failure_probability * 100).toFixed(1)}%`));
      tr.appendChild(createEl("td", "", a.severity));

      const drivers = (a.top_drivers || []).slice(0, 2).map((d) => `${d.label}: ${d.value}${d.unit}`).join(", ");
      tr.appendChild(createEl("td", "", drivers));

      const whText = a.webhook_http_code ? `${a.webhook_status} (${a.webhook_http_code})` : a.webhook_status;
      tr.appendChild(createEl("td", "", whText));
      tr.appendChild(createEl("td", "", a.status));

      const actionTd = createEl("td");
      if (a.status === "OPEN") {
        const ackBtn = createEl("button", "btn btn-xs", "Acknowledge");
        ackBtn.type = "button";
        ackBtn.addEventListener("click", async () => {
          const res = await fetch(`/api/alerts/${a.id}/acknowledge`, { method: "POST" });
          if (res.ok) {
            const updated = await res.json();
            const idx = state.alerts.findIndex((item) => item.id === a.id);
            if (idx !== -1) state.alerts[idx] = updated;
            renderKpis();
            renderAlerts();
          }
        });
        actionTd.appendChild(ackBtn);
      } else {
        actionTd.textContent = "—";
      }
      tr.appendChild(actionTd);
      els.alertsTableBody.appendChild(tr);
    });
  }

  function renderWebhooks() {
    els.webhookList.replaceChildren();
    if (!state.webhookDeliveries.length) {
      els.webhookList.appendChild(createEl("p", "empty-cell", "No webhook deliveries recorded yet."));
      return;
    }

    state.webhookDeliveries.forEach((d) => {
      const item = createEl("div", "webhook-item");
      item.appendChild(
        createEl(
          "strong",
          "",
          `Delivery #${d.id} · Alert #${d.alert_id ?? "-"} · Received ${formatTime(d.received_at_utc)}`
        )
      );
      item.appendChild(createEl("pre", "", JSON.stringify(d.payload, null, 2)));
      els.webhookList.appendChild(item);
    });
  }

  function renderModelMetrics() {
    els.modelMetricsView.replaceChildren();
    const evals = state.modelMetrics?.evaluations || {};
    Object.entries(evals).forEach(([modelName, m]) => {
      const box = createEl("div", "metric-box");
      const isSelected = modelName === state.modelMetrics.selected_model;
      box.appendChild(createEl("h3", "", `${modelName}${isSelected ? " (Active)" : ""}`));

      const rows = [
        ["ROC-AUC", m.roc_auc],
        ["PR-AUC", m.pr_auc],
        ["Precision @ 0.70", m.threshold_0_70?.precision],
        ["Recall @ 0.70", m.threshold_0_70?.recall],
        ["F1 @ 0.70", m.threshold_0_70?.f1],
        ["Confusion Matrix @ 0.70", JSON.stringify(m.threshold_0_70?.confusion_matrix)],
      ];
      rows.forEach(([k, v]) => {
        const kv = createEl("div", "metric-kv");
        kv.appendChild(createEl("span", "", k));
        kv.appendChild(createEl("strong", "", v ?? "--"));
        box.appendChild(kv);
      });
      els.modelMetricsView.appendChild(box);
    });

    const importances = state.modelMetrics?.sensor_importances || {};
    if (Object.keys(importances).length) {
      const box = createEl("div", "metric-box");
      box.appendChild(createEl("h3", "", "Sensor Importance Share"));
      Object.entries(importances)
        .sort((a, b) => b[1] - a[1])
        .forEach(([sensor, weight]) => {
          const kv = createEl("div", "metric-kv");
          const label = state.sensorMetadata[sensor]?.label || sensor;
          kv.appendChild(createEl("span", "", label));
          kv.appendChild(createEl("strong", "", `${(weight * 100).toFixed(1)}%`));
          box.appendChild(kv);
        });
      els.modelMetricsView.appendChild(box);
    }
  }

  function drawChart() {
    const canvas = els.telemetryChart;
    if (!canvas) return;
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(320, Math.floor(rect.width));
    const height = Math.max(220, Math.floor(rect.height));

    canvas.width = width * dpr;
    canvas.height = height * dpr;

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const series = state.history.get(state.selectedMachineId) || [];
    const metric = state.selectedMetric;
    const isProb = metric === "failure_probability";

    els.chartCaption.textContent = `${state.selectedMachineId} · ${series.length} samples`;

    const pad = { top: 18, right: 20, bottom: 28, left: 52 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    if (series.length < 2) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "13px sans-serif";
      ctx.fillText("Waiting for telemetry samples...", pad.left, pad.top + 30);
      return;
    }

    const values = series.map((p) => Number(p[metric] ?? 0));
    let minVal = isProb ? 0 : Math.min(...values);
    let maxVal = isProb ? 1 : Math.max(...values);
    if (!isProb) {
      const span = Math.max(1e-3, maxVal - minVal);
      minVal -= span * 0.15;
      maxVal += span * 0.15;
    }

    // Horizontal grid & Y labels
    ctx.strokeStyle = "rgba(37, 52, 85, 0.7)";
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px monospace";
    ctx.lineWidth = 1;

    for (let i = 0; i <= 4; i++) {
      const frac = i / 4;
      const y = pad.top + plotH * (1 - frac);
      const val = minVal + (maxVal - minVal) * frac;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(width - pad.right, y);
      ctx.stroke();
      ctx.fillText(isProb ? `${Math.round(val * 100)}%` : val.toFixed(1), 6, y + 4);
    }

    // Threshold reference line when plotting failure probability
    if (isProb) {
      const ty = pad.top + plotH * (1 - state.threshold);
      ctx.save();
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = "#ef4444";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(pad.left, ty);
      ctx.lineTo(width - pad.right, ty);
      ctx.stroke();
      ctx.fillStyle = "#fca5a5";
      ctx.fillText(`Threshold ${(state.threshold * 100).toFixed(0)}%`, pad.left + 8, ty - 6);
      ctx.restore();
    }

    // Series line & gradient fill
    const points = values.map((v, idx) => {
      const x = pad.left + (idx / Math.max(1, values.length - 1)) * plotW;
      const y = pad.top + (1 - (v - minVal) / Math.max(1e-6, maxVal - minVal)) * plotH;
      return { x, y };
    });

    ctx.beginPath();
    points.forEach((pt, idx) => (idx === 0 ? ctx.moveTo(pt.x, pt.y) : ctx.lineTo(pt.x, pt.y)));
    ctx.strokeStyle = isProb ? "#f43f5e" : "#38bdf8";
    ctx.lineWidth = 2.2;
    ctx.stroke();

    const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + plotH);
    grad.addColorStop(0, isProb ? "rgba(244, 63, 94, 0.28)" : "rgba(56, 189, 248, 0.28)");
    grad.addColorStop(1, "rgba(11, 17, 32, 0.0)");

    ctx.lineTo(points[points.length - 1].x, pad.top + plotH);
    ctx.lineTo(points[0].x, pad.top + plotH);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // First & last timestamp ticks
    ctx.fillStyle = "#94a3b8";
    ctx.fillText(formatTime(series[0].timestamp), pad.left, height - 8);
    const endLabel = formatTime(series[series.length - 1].timestamp);
    ctx.fillText(endLabel, width - pad.right - ctx.measureText(endLabel).width, height - 8);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
