(() => {
  const MAX_HISTORY = 45;
  const STALE_THRESHOLD_MS = 5000;
  const SENSOR_FAULT_BITS = {
    engine_temp_c: 1,
    battery_voltage_v: 2,
    vehicle_speed_kmh: 4,
    oil_pressure_kpa: 8,
    rpm: 16,
    brake_temp_c: 32,
  };

  const chartHistory = [];
  let ws = null;
  let currentLang = localStorage.getItem("qnx_sentinel_lang") || "en";
  let localeBundle = { lang: "en", strings: {}, modes: {}, levels: {}, rules: {}, features: {}, templates: {} };
  let lastPacketReceivedAtMs = 0;
  let lastKnownTotalAlerts = -1;
  let alertSyncInFlight = false;
  let telemetryMode = "simulator";

  let lastState = {
    packet: null,
    ml: null,
    stats: null,
    qnxConnected: false,
    wsConnected: false,
    simulator: null,
    alerts: [],
    predictions: [],
    mlMetrics: null,
  };

  const $ = (id) => document.getElementById(id);

  function tStr(key, fallback) {
    return (localeBundle.strings && localeBundle.strings[key]) || fallback;
  }

  function tLevel(code) {
    const u = String(code || "").toUpperCase();
    const lv = localeBundle.levels || {};
    if (u === "LOW") return lv.LOW || "LOW RISK";
    if (u === "MEDIUM") return lv.MEDIUM || "MEDIUM RISK";
    if (u === "HIGH") return lv.HIGH || "HIGH RISK";
    if (u === "CRITICAL_RISK") return lv.CRITICAL_RISK || "CRITICAL RISK";
    if (u === "SENSOR_FAULT") return lv.SENSOR_FAULT || "SENSOR FAULT";
    if (u === "UNKNOWN") return lv.UNKNOWN || "UNKNOWN";
    if (u === "SKIPPED") return lv.SKIPPED || "SKIPPED";
    return lv[u] || u;
  }

  function tFeature(name) {
    return (localeBundle.features && localeBundle.features[name]) || name;
  }

  function formatDriverTag(f, totalImpact) {
    if (!f || !f.feature) return "--";
    const label = tFeature(f.feature);
    if (f.z_score !== undefined && f.z_score !== null && Number.isFinite(Number(f.z_score))) {
      const z = Number(f.z_score);
      const sign = z >= 0 ? "+" : "";
      const pct = (f.contribution_pct !== undefined && f.contribution_pct !== null && Number.isFinite(Number(f.contribution_pct)))
        ? ` (${Number(f.contribution_pct).toFixed(1)}%)`
        : "";
      return `${label}: z=${sign}${z.toFixed(2)}${pct}`;
    }
    if (f.risk_impact !== undefined && f.risk_impact !== null && Number.isFinite(Number(f.risk_impact))) {
      const imp = Number(f.risk_impact);
      const sign = f.direction === "high" ? "+" : (f.direction === "low" ? "-" : "");
      const share = totalImpact > 0 ? ` (${((Math.max(0, imp) / totalImpact) * 100).toFixed(1)}%)` : "";
      return `${label}: ${sign}${imp.toFixed(2)}${share}`;
    }
    return label;
  }

  function formatTopDriverCell(factors) {
    const f = factors && factors[0];
    if (!f || !f.feature) return "--";
    const label = tFeature(f.feature);
    if (f.z_score !== undefined && f.z_score !== null && Number.isFinite(Number(f.z_score))) {
      const z = Number(f.z_score);
      const sign = z >= 0 ? "+" : "";
      return `${label} (z=${sign}${z.toFixed(2)})`;
    }
    if (f.risk_impact !== undefined && f.risk_impact !== null && Number.isFinite(Number(f.risk_impact))) {
      const imp = Number(f.risk_impact);
      const sign = f.direction === "high" ? "+" : (f.direction === "low" ? "-" : "");
      return `${label} (${sign}${imp.toFixed(2)})`;
    }
    return label;
  }

  function tRules(summary) {
    const raw = String(summary || "all_sensors_within_nominal_limits");
    const rules = localeBundle.rules || {};
    return raw.split(",").map((tok) => {
      const k = tok.trim();
      return rules[k] || k.replaceAll("_", " ");
    }).join(", ");
  }

  function formatMlExplanation(ml) {
    if (!ml) return tStr("ml.waiting", "Awaiting ML inference packet...");
    const tpl = localeBundle.templates || {};
    if (ml.ml_skipped) {
      const reason = String(ml.ml_skip_reason || "SENSOR_FAULT");
      if (tpl.ml_skipped) return tpl.ml_skipped.replace("{reason}", reason);
      return ml.risk_explanation || ml.anomaly_explanation || reason;
    }
    const riskLevel = String(ml.risk_level || "Low");
    const riskKey = riskLevel.toUpperCase() === "CRITICAL" ? "CRITICAL_RISK" : riskLevel.toUpperCase();
    const conf = (Number(ml.predicted_class_confidence ?? (1 - (ml.risk_probability || 0))) * 100).toFixed(1);
    const elev = (Number(ml.risk_probability || 0) * 100).toFixed(1);
    if (riskLevel === "Low" && tpl.ml_low) return tpl.ml_low.replace("{conf}", conf);
    if (tpl.ml_elevated) {
      return tpl.ml_elevated.replace("{risk}", tLevel(riskKey)).replace("{conf}", conf).replace("{elev}", elev);
    }
    return ml.risk_explanation || ml.anomaly_explanation || "";
  }

  function applyStaticTranslations() {
    document.documentElement.lang = localeBundle.lang || currentLang;
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      const val = localeBundle.strings && localeBundle.strings[key];
      if (val) el.textContent = val;
    });
    const modes = localeBundle.modes || {};
    const simSel = $("sim-mode");
    if (simSel) {
      Array.from(simSel.options).forEach((opt) => {
        if (modes[opt.value]) opt.textContent = modes[opt.value];
      });
    }
  }

  async function setLanguage(lang) {
    currentLang = lang;
    localStorage.setItem("qnx_sentinel_lang", lang);
    try {
      const res = await fetch(`/api/i18n/${encodeURIComponent(lang)}`);
      if (res.ok) localeBundle = await res.json();
    } catch (_) {}
    applyStaticTranslations();
    renderTelemetry(lastState.packet, lastState.ml);
    updateKPIs(lastState.stats, lastState.qnxConnected, lastState.simulator);
    renderTables(lastState.alerts, lastState.predictions);
    updateWsBadge(lastState.wsConnected);
    updateStaleBanner();
  }

  function applyLevelClass(el, level) {
    if (!el) return;
    el.classList.remove("level-normal", "level-warning", "level-critical", "level-fault", "level-unknown");
    const u = String(level || "").toUpperCase();
    if (u.includes("FAULT")) el.classList.add("level-fault");
    else if (u === "UNKNOWN" || u === "SKIPPED") el.classList.add("level-unknown");
    else if (u.includes("CRIT")) el.classList.add("level-critical");
    else if (u.includes("WARN") || u.includes("HIGH") || u.includes("MED")) el.classList.add("level-warning");
    else el.classList.add("level-normal");
  }

  function formatTime(ms) {
    return ms ? new Date(Number(ms)).toLocaleTimeString() : "--";
  }

  function updateProvenanceBadge(packet) {
    const badge = $("badge-sim");
    if (!badge) return;
    if (!packet) {
      badge.textContent = telemetryMode === "hardware"
        ? tStr("badge.hardware", "HARDWARE TELEMETRY")
        : tStr("badge.simulated", "SIMULATED TELEMETRY");
      badge.className = telemetryMode === "hardware" ? "badge badge-ok" : "badge badge-info";
      return;
    }
    const provMode = String(packet.provenance_mode || (packet.is_simulated ? "simulated" : "hardware")).toLowerCase();
    if (provMode === "provenance_mismatch") {
      badge.textContent = tStr("badge.provenance_mismatch", "PROVENANCE MISMATCH");
      badge.className = "badge badge-crit";
    } else if (provMode === "hardware" || packet.is_simulated === false) {
      badge.textContent = tStr("badge.hardware", "HARDWARE TELEMETRY");
      badge.className = "badge badge-ok";
    } else {
      badge.textContent = tStr("badge.simulated", "SIMULATED TELEMETRY");
      badge.className = "badge badge-info";
    }
  }

  function updateSensorGauge(key, value, minV, maxV, warnCheck, critCheck, faultMask) {
    const valEl = $(`val-${key}`);
    const barEl = $(`bar-${key}`);
    const cardEl = document.querySelector(`.sensor-card[data-sensor="${key}"]`);
    if (!valEl || !barEl) return;

    const faultBit = SENSOR_FAULT_BITS[key] || 0;
    const isBitFaulted = (Number(faultMask || 0) & faultBit) !== 0;
    const num = Number(value);
    const isValid = value !== undefined && value !== null && Number.isFinite(num);
    if (cardEl) cardEl.classList.toggle("is-faulted", isBitFaulted || !isValid);

    if (isBitFaulted || !isValid) {
      valEl.textContent = isBitFaulted ? "FAULT" : "--";
      barEl.style.width = "100%";
      barEl.style.backgroundColor = "#f97316";
      return;
    }

    valEl.textContent = Number.isInteger(num) ? String(num) : num.toFixed(key === "battery_voltage_v" ? 2 : 1);
    const pct = Math.max(4, Math.min(100, ((num - minV) / (maxV - minV)) * 100));
    barEl.style.width = `${pct.toFixed(1)}%`;

    if (critCheck(num)) barEl.style.backgroundColor = "#ef4444";
    else if (warnCheck(num)) barEl.style.backgroundColor = "#f59e0b";
    else barEl.style.backgroundColor = "#10b981";
  }

  function renderTelemetry(packet, ml) {
    if (!packet) {
      updateProvenanceBadge(null);
      return;
    }
    lastState.packet = packet;
    lastState.ml = ml;

    const faultMask = Number(packet.rule_fault_mask || 0);
    const rpmVal = Number(packet.rpm);
    const engineRunning = Number.isFinite(rpmVal) && rpmVal >= 300.0;

    updateProvenanceBadge(packet);
    updateSensorGauge("engine_temp_c", packet.engine_temp_c, 60, 125, (v) => v >= 98.0, (v) => v >= 110.0, faultMask);
    updateSensorGauge("battery_voltage_v", packet.battery_voltage_v, 10.0, 15.6, (v) => v <= 12.1 || v >= 15.2, (v) => v <= 11.4, faultMask);
    updateSensorGauge("vehicle_speed_kmh", packet.vehicle_speed_kmh, 0, 160, (v) => v >= 110.0, (v) => v >= 135.0, faultMask);
    updateSensorGauge("oil_pressure_kpa", packet.oil_pressure_kpa, 0, 420, (v) => engineRunning && v <= 180.0, (v) => engineRunning && v <= 130.0, faultMask);
    updateSensorGauge("rpm", packet.rpm, 0, 6200, (v) => v >= 4000.0, (v) => v >= 5200.0, faultMask);
    updateSensorGauge("brake_temp_c", packet.brake_temp_c, 25, 480, (v) => v >= 320.0, (v) => v >= 420.0, faultMask);

    const qnxLevel = String(packet.rule_safety_level || "NORMAL").toUpperCase();
    const qnxPill = $("qnx-level-pill");
    qnxPill.textContent = tLevel(qnxLevel);
    applyLevelClass(qnxPill, qnxLevel);
    $("qnx-summary-text").textContent = tRules(packet.rule_summary);
    $("qnx-latency").textContent = packet.ipc_latency_us ?? "--";
    $("qnx-eval-us").textContent = packet.safety_eval_us ?? "--";
    $("qnx-ipc-rtt").textContent = packet.ipc_roundtrip_us ?? "--";
    $("qnx-pulses").textContent = packet.heartbeat_pulses ?? "--";
    $("qnx-msg-count").textContent = packet.ipc_messages_processed ?? "--";
    $("qnx-uptime").textContent = packet.uptime_sec ?? "--";
    if (packet.data_free_mb !== undefined) {
      $("health-qnx-disk").textContent = `${Number(packet.data_free_mb).toFixed(2)} MB`;
    }

    if (ml) {
      const eyebrow = $("ml-eyebrow");
      const modelLabel = ml.selected_risk_model || (lastState.mlMetrics && lastState.mlMetrics.risk && lastState.mlMetrics.risk.selected_model);
      if (eyebrow) {
        eyebrow.textContent = modelLabel ? `IsolationForest + ${modelLabel}` : tStr("ml.eyebrow", "Adaptive IsolationForest + Risk Classifier");
      }

      const riskPill = $("ml-risk-pill");
      const driversEl = $("ml-drivers");

      if (ml.ml_skipped) {
        riskPill.textContent = tLevel("SKIPPED");
        applyLevelClass(riskPill, "UNKNOWN");
        $("ml-explanation-text").textContent = formatMlExplanation(ml);
        $("ml-anomaly-flag").textContent = tLevel("SKIPPED");
        $("ml-anomaly-score").textContent = "--";
        $("ml-risk-prob").textContent = "--";
        if (driversEl) driversEl.replaceChildren();
        return;
      }

      const riskLevel = String(ml.risk_level || "Low");
      const riskKey = riskLevel.toUpperCase() === "CRITICAL" ? "CRITICAL_RISK" : riskLevel.toUpperCase();
      riskPill.textContent = tLevel(riskKey);
      applyLevelClass(riskPill, riskLevel);
      $("ml-explanation-text").textContent = formatMlExplanation(ml);
      $("ml-anomaly-flag").textContent = ml.anomaly_flag ? tLevel("ANOMALY") : tLevel("NORMAL");
      $("ml-anomaly-score").textContent = Number(ml.anomaly_score || 0).toFixed(3);
      $("ml-risk-prob").textContent = `${(Number(ml.risk_probability || 0) * 100).toFixed(1)}%`;

      if (driversEl) {
        const factors = (ml.top_risk_factors && ml.top_risk_factors.length > 0)
          ? ml.top_risk_factors
          : (ml.top_contributing_features || []);
        const totalImpact = factors.reduce((acc, item) => acc + Math.max(0, Number((item && item.risk_impact) || 0)), 0);
        const nodes = factors.slice(0, 4).map((f) => {
          const span = document.createElement("span");
          span.className = "driver-tag mono";
          span.textContent = formatDriverTag(f, totalImpact);
          return span;
        });
        driversEl.replaceChildren(...nodes);
      }
    }
  }

  function drawChart() {
    const canvas = $("telemetry-chart");
    if (!canvas) return;
    const dpr = Math.max(1, Math.min(window.devicePixelRatio || 1, 2.5));
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(320, Math.round(rect.width || canvas.clientWidth || 840));
    const cssH = 270;
    const targetW = Math.round(cssW * dpr);
    const targetH = Math.round(cssH * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    ctx.strokeStyle = "#1f2a40";
    ctx.lineWidth = 1;
    for (let i = 1; i <= 4; i++) {
      const y = (cssH / 5) * i;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(cssW, y);
      ctx.stroke();
    }

    if (chartHistory.length < 2) return;

    const plotSeries = (getter, minV, maxV, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      let started = false;
      chartHistory.forEach((pt, idx) => {
        const val = getter(pt);
        if (!Number.isFinite(val)) return;
        const x = (idx / Math.max(MAX_HISTORY - 1, chartHistory.length - 1)) * (cssW - 24) + 12;
        const norm = (val - minV) / (maxV - minV);
        const y = cssH - 16 - Math.max(0, Math.min(1, norm)) * (cssH - 32);
        if (!started) { ctx.moveTo(x, y); started = true; }
        else ctx.lineTo(x, y);
      });
      if (started) ctx.stroke();
    };

    plotSeries((p) => Number(p.engine_temp_c), 60, 140, "#f59e0b");
    plotSeries((p) => Number(p.brake_temp_c) / 3.0, 20, 160, "#ef4444");
    plotSeries((p) => Number(p.vehicle_speed_kmh), 0, 160, "#38bdf8");
    plotSeries((p) => Number(p.battery_voltage_v) * 10.0, 90, 160, "#10b981");
  }

  function formatAlertMessage(a) {
    const tpl = localeBundle.templates || {};
    if (a.alert_source === "qnx_rule_engine" && tpl.alert_qnx) return tpl.alert_qnx.replace("{reasons}", tRules(a.reason_code));
    if (a.alert_source === "qnx_sensor_validation" && tpl.alert_fault) return tpl.alert_fault.replace("{reasons}", tRules(a.reason_code));
    if (a.alert_source === "qnx_provenance_guard" && tpl.alert_provenance) return tpl.alert_provenance;
    if (a.alert_source === "ml_predictive" && tpl.alert_ml) return tpl.alert_ml;
    return String(a.message || "");
  }

  function createCell(text, className = "", bold = false) {
    const td = document.createElement("td");
    if (className) td.className = className;
    if (bold) {
      const strong = document.createElement("strong");
      strong.textContent = String(text);
      td.appendChild(strong);
    } else {
      td.textContent = String(text);
    }
    return td;
  }

  function renderTables(alerts, predictions) {
    if (alerts) lastState.alerts = alerts;
    if (predictions) lastState.predictions = predictions;

    const alertsBody = $("alerts-tbody");
    if (alerts && alertsBody) {
      const rows = alerts.slice(0, 20).map((a) => {
        const tr = document.createElement("tr");
        const sev = String(a.severity || "").toUpperCase();
        const sevClass = sev === "CRITICAL" ? "text-crit" : (sev === "SENSOR_FAULT" ? "text-fault" : "text-warn");
        tr.appendChild(createCell(formatTime(a.timestamp_ms), "mono"));
        tr.appendChild(createCell(tLevel(sev), `mono ${sevClass}`, true));
        tr.appendChild(createCell(String(a.alert_source || ""), "mono"));
        tr.appendChild(createCell(formatAlertMessage(a)));
        return tr;
      });
      alertsBody.replaceChildren(...rows);
    }

    const mlBody = $("ml-tbody");
    if (predictions && mlBody) {
      const rows = predictions.slice(0, 20).map((p) => {
        const tr = document.createElement("tr");
        const riskUpper = String(p.risk_level || "Unknown").toUpperCase();
        const riskKey = riskUpper === "CRITICAL" ? "CRITICAL_RISK" : riskUpper;
        const factors = (p.top_risk_factors && p.top_risk_factors.length > 0)
          ? p.top_risk_factors
          : (p.top_contributing_features || []);
        const top = formatTopDriverCell(factors);

        const riskTd = document.createElement("td");
        riskTd.className = "mono";
        const riskStrong = document.createElement("strong");
        riskStrong.textContent = tLevel(riskKey);
        riskTd.appendChild(riskStrong);
        riskTd.appendChild(document.createTextNode(` (${(Number(p.risk_probability || 0) * 100).toFixed(0)}%)`));

        tr.appendChild(createCell(formatTime(p.timestamp_ms), "mono"));
        tr.appendChild(riskTd);
        tr.appendChild(createCell(`${p.anomaly_flag ? tLevel("YES") : tLevel("NO")} (${Number(p.anomaly_score || 0).toFixed(2)})`, "mono"));
        tr.appendChild(createCell(top, "mono"));
        return tr;
      });
      mlBody.replaceChildren(...rows);
    }
  }

  function updateKPIs(stats, qnxConnected, simStatus) {
    if (stats) lastState.stats = stats;
    lastState.qnxConnected = Boolean(qnxConnected);
    if (simStatus) lastState.simulator = simStatus;

    if (lastState.stats) {
      $("kpi-readings").textContent = lastState.stats.total_readings ?? 0;
      $("kpi-warnings").textContent = lastState.stats.warning_alerts ?? 0;
      $("kpi-criticals").textContent = lastState.stats.critical_alerts ?? 0;
      $("kpi-faults").textContent = lastState.stats.sensor_fault_alerts ?? 0;
      $("kpi-predictions").textContent = lastState.stats.total_ml_predictions ?? 0;
      $("kpi-prov").textContent = lastState.stats.provenance_mismatch_alerts ?? 0;
    }

    const qnxBadge = $("badge-qnx");
    if (lastState.qnxConnected) {
      qnxBadge.textContent = tStr("badge.qnx_live", "QNX 8.0: LIVE");
      qnxBadge.className = "badge badge-ok";
    } else {
      qnxBadge.textContent = tStr("badge.qnx_offline", "QNX: OFFLINE");
      qnxBadge.className = "badge badge-warn";
    }

    const hwLocked = telemetryMode === "hardware";
    $("sim-mode").disabled = hwLocked;
    $("btn-sim-start").disabled = hwLocked;
    $("btn-sim-stop").disabled = hwLocked;

    if (hwLocked) {
      $("sim-status-text").textContent = tStr("sim.hardware_locked", "Simulator locked (HARDWARE mode active)");
    } else if (lastState.simulator) {
      const s = lastState.simulator;
      const modeName = (localeBundle.modes && localeBundle.modes[s.mode]) || s.mode;
      $("sim-status-text").textContent = s.running
        ? `${tStr("sim.streaming", "Streaming")}: ${modeName} (${s.samples_sent} ${tStr("sim.sent", "sent")})`
        : `${tStr("sim.stopped", "Stopped")} (${s.samples_sent} ${tStr("sim.sent", "sent")})`;
      if (s.mode) $("sim-mode").value = s.mode;
    }
  }

  function updateWsBadge(connected) {
    lastState.wsConnected = connected;
    const b = $("badge-ws");
    if (connected) {
      b.textContent = tStr("badge.ws_connected", "WS: CONNECTED");
      b.className = "badge badge-ok";
    } else {
      b.textContent = tStr("badge.ws_reconnecting", "WS: RECONNECTING");
      b.className = "badge badge-warn";
    }
  }

  function updateStaleBanner() {
    const banner = $("stale-banner");
    if (!banner) return;
    const ageMs = lastPacketReceivedAtMs > 0 ? (Date.now() - lastPacketReceivedAtMs) : Infinity;
    const simRunning = Boolean(lastState.simulator && lastState.simulator.running);
    const isStale = !lastState.qnxConnected || !lastState.wsConnected || (simRunning && ageMs > STALE_THRESHOLD_MS) || (lastPacketReceivedAtMs === 0 && Boolean(lastState.packet));
    banner.classList.toggle("hidden", !isStale);
  }

  async function syncAlertsIfNeeded(stats) {
    if (!stats || alertSyncInFlight) return;
    const nextCount = Number(stats.total_alerts ?? -1);
    if (nextCount < 0 || nextCount === lastKnownTotalAlerts) return;
    lastKnownTotalAlerts = nextCount;
    alertSyncInFlight = true;
    try {
      const res = await fetch("/api/alerts?limit=20");
      if (res.ok) {
        const data = await res.json();
        renderTables(data.alerts || [], null);
      }
    } catch (_) {
    } finally {
      alertSyncInFlight = false;
    }
  }

  async function loadInitialState() {
    const [ovRes, rdRes, alRes, prRes] = await Promise.all([
      fetch("/api/overview"),
      fetch("/api/readings?limit=45"),
      fetch("/api/alerts?limit=20"),
      fetch("/api/predictions?limit=20"),
    ]);
    const ov = await ovRes.json();
    const rd = await rdRes.json();
    const al = await alRes.json();
    const pr = await prRes.json();

    telemetryMode = String(ov.telemetry_mode || "simulator").toLowerCase();
    lastState.mlMetrics = ov.ml_metrics || null;
    if (ov.stats && ov.stats.total_alerts !== undefined) lastKnownTotalAlerts = Number(ov.stats.total_alerts);

    chartHistory.length = 0;
    (rd.readings || []).forEach((r) => chartHistory.push(r));
    drawChart();
    renderTelemetry(ov.latest_reading, ov.latest_ml);
    renderTables(al.alerts || [], pr.predictions || []);
    updateKPIs(ov.stats, ov.qnx_core?.connected, ov.simulator);

    const anom = ov.ml_metrics?.anomaly;
    const risk = ov.ml_metrics?.risk;
    if (anom?.roc_auc) $("health-anom-metrics").textContent = `IForest ROC-AUC ${anom.roc_auc} | F1 ${anom.f1_score}`;
    if (risk?.accuracy) $("health-risk-metrics").textContent = `${risk.selected_model} Acc ${(risk.accuracy * 100).toFixed(1)}%`;
    if (risk?.selected_model && !lastState.ml) $("ml-eyebrow").textContent = `IsolationForest + ${risk.selected_model}`;
    updateStaleBanner();
  }

  function connectWebSocket() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${location.host}/ws/telemetry`);
    ws.onopen = () => { updateWsBadge(true); updateStaleBanner(); };
    ws.onclose = () => { updateWsBadge(false); updateStaleBanner(); setTimeout(connectWebSocket, 1500); };
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "telemetry_update") {
        lastPacketReceivedAtMs = Date.now();
        if (msg.telemetry_mode) telemetryMode = String(msg.telemetry_mode).toLowerCase();
        chartHistory.push(msg.telemetry);
        while (chartHistory.length > MAX_HISTORY) chartHistory.shift();
        drawChart();
        renderTelemetry(msg.telemetry, msg.ml);

        if (msg.ml && !msg.ml.ml_skipped) {
          const entry = {
            timestamp_ms: msg.telemetry?.timestamp_ms,
            risk_level: msg.ml.risk_level,
            risk_probability: msg.ml.risk_probability,
            anomaly_flag: msg.ml.anomaly_flag,
            anomaly_score: msg.ml.anomaly_score,
            top_risk_factors: msg.ml.top_risk_factors || [],
            top_contributing_features: msg.ml.top_contributing_features || [],
          };
          renderTables(null, [entry, ...(lastState.predictions || [])].slice(0, 20));
        }

        updateKPIs(msg.stats, msg.qnx_connected, msg.simulator);
        syncAlertsIfNeeded(msg.stats);
        updateStaleBanner();
      }
    };
  }

  $("lang-select").value = currentLang;
  $("lang-select").addEventListener("change", (e) => setLanguage(e.target.value));

  $("btn-sim-start").addEventListener("click", async () => {
    const mode = $("sim-mode").value;
    const res = await fetch("/api/simulator/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode, interval: 1.0 }),
    });
    if (res.ok) { updateKPIs(null, lastState.qnxConnected, await res.json()); updateStaleBanner(); }
  });

  $("btn-sim-stop").addEventListener("click", async () => {
    const res = await fetch("/api/simulator/stop", { method: "POST" });
    if (res.ok) { updateKPIs(null, lastState.qnxConnected, await res.json()); updateStaleBanner(); }
  });

  $("sim-mode").addEventListener("change", async () => {
    const mode = $("sim-mode").value;
    const res = await fetch("/api/simulator/mode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode }),
    });
    if (res.ok) updateKPIs(null, lastState.qnxConnected, await res.json());
  });

  window.addEventListener("resize", () => drawChart());
  setInterval(updateStaleBanner, 1500);
  setLanguage(currentLang).then(loadInitialState).then(connectWebSocket);
})();

/* === NAVIGATION & FINAL POLISH JS === */
(() => {
  const body = document.body;
  const toggleBtn = document.getElementById("sidebar-toggle");
  const closeBtn = document.getElementById("sidebar-close-btn");
  const collapseBtn = document.getElementById("sidebar-collapse-btn");
  const backdrop = document.getElementById("sidebar-backdrop");
  const topbar = document.getElementById("main-topbar");
  const navItems = Array.from(document.querySelectorAll(".sidebar-nav .nav-item[data-target]"));
  const sections = Array.from(document.querySelectorAll("[data-section]"));

  let clickLockUntil = 0;

  function setActiveNav(targetId) {
    navItems.forEach((btn) => {
      const isActive = btn.dataset.target === targetId;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-current", isActive ? "true" : "false");
    });
  }

  function getTopOffset() {
    return (topbar ? Math.ceil(topbar.getBoundingClientRect().height) : 72) + 16;
  }

  function closeMobileDrawer() {
    body.classList.remove("sidebar-open");
    if (toggleBtn) toggleBtn.setAttribute("aria-expanded", "false");
  }

  function openMobileDrawer() {
    body.classList.add("sidebar-open");
    if (toggleBtn) toggleBtn.setAttribute("aria-expanded", "true");
  }

  try {
    if (localStorage.getItem("sentinel_sidebar_collapsed") === "1") {
      body.classList.add("sidebar-collapsed");
      if (collapseBtn) collapseBtn.setAttribute("aria-expanded", "false");
    }
  } catch (_) {}

  if (collapseBtn) {
    collapseBtn.addEventListener("click", () => {
      const collapsed = body.classList.toggle("sidebar-collapsed");
      collapseBtn.setAttribute("aria-expanded", collapsed ? "false" : "true");
      try { localStorage.setItem("sentinel_sidebar_collapsed", collapsed ? "1" : "0"); } catch (_) {}
      setTimeout(() => window.dispatchEvent(new Event("resize")), 240);
    });
  }

  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => (body.classList.contains("sidebar-open") ? closeMobileDrawer() : openMobileDrawer()));
  }
  if (closeBtn) closeBtn.addEventListener("click", closeMobileDrawer);
  if (backdrop) backdrop.addEventListener("click", closeMobileDrawer);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeMobileDrawer(); });

  navItems.forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.dataset.target;
      const sec = document.querySelector(`[data-section="${targetId}"]`);
      setActiveNav(targetId);
      clickLockUntil = Date.now() + 750;
      if (sec) {
        const y = sec.getBoundingClientRect().top + window.scrollY - getTopOffset();
        window.scrollTo({ top: Math.max(0, y), behavior: "smooth" });
      }
      closeMobileDrawer();
    });
  });

  let scrollTicking = false;
  function updateActiveOnScroll() {
    scrollTicking = false;
    if (Date.now() < clickLockUntil || sections.length === 0) return;
    const atBottom = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 10;
    if (atBottom) {
      setActiveNav(sections[sections.length - 1].getAttribute("data-section"));
      return;
    }
    const probeY = getTopOffset() + 28;
    let current = sections[0].getAttribute("data-section");
    for (const s of sections) {
      if (s.getBoundingClientRect().top <= probeY) {
        current = s.getAttribute("data-section");
      }
    }
    setActiveNav(current);
  }
  window.addEventListener("scroll", () => {
    if (!scrollTicking) {
      scrollTicking = true;
      window.requestAnimationFrame(updateActiveOnScroll);
    }
  }, { passive: true });
  updateActiveOnScroll();

  const emptyConfig = [
    { id: "alerts-tbody", cols: 5, msg: "No safety alerts recorded yet." },
    { id: "ml-tbody", cols: 4, msg: "Awaiting live ML predictions..." },
    { id: "events-tbody", cols: 3, msg: "No system events logged yet." },
  ];
  function ensureEmptyRow(tbody, cols, msg) {
    if (!tbody || tbody.children.length > 0) return;
    const tr = document.createElement("tr");
    tr.className = "empty-state-row";
    const td = document.createElement("td");
    td.colSpan = cols;
    td.textContent = msg;
    tr.appendChild(td);
    tbody.appendChild(tr);
  }
  emptyConfig.forEach(({ id, cols, msg }) => {
    const tbody = document.getElementById(id);
    if (!tbody) return;
    const table = tbody.closest("table");
    const colCount = (table && table.querySelectorAll("thead th").length) || cols;
    ensureEmptyRow(tbody, colCount, msg);
    new MutationObserver(() => {
      if (tbody.children.length === 0) ensureEmptyRow(tbody, colCount, msg);
    }).observe(tbody, { childList: true });
  });
})();
