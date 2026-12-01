(() => {
  "use strict";

  const statusBanner = document.getElementById("status-banner");
  const backendBadge = document.getElementById("backend-badge");
  const demoBtn = document.getElementById("run-demo-btn");
  const uploadForm = document.getElementById("upload-form");
  const uploadBtn = document.getElementById("upload-btn");

  const metricFrames = document.getElementById("metric-frames");
  const metricDetections = document.getElementById("metric-detections");
  const metricGeoError = document.getElementById("metric-geo-error");
  const metricRecs = document.getElementById("metric-recs");

  const evalContent = document.getElementById("eval-content");
  const artifactsList = document.getElementById("artifacts-list");
  const videoWrap = document.getElementById("video-preview-wrap");
  const annotatedVideo = document.getElementById("annotated-video");
  const execSummary = document.getElementById("exec-summary");
  const recsTbody = document.getElementById("recommendations-tbody");
  const agentsGrid = document.getElementById("agents-grid");

  const toggleDetections = document.getElementById("toggle-detections");
  const toggleRoads = document.getElementById("toggle-roads");
  const toggleRoutes = document.getElementById("toggle-routes");

  let mapInstance = null;
  let detectionsLayer = null;
  let roadsLayer = null;
  let routesLayer = null;
  let latestResult = null;

  function escapeHtml(raw) {
    return String(raw ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function setStatus(message, tone = "neutral") {
    statusBanner.textContent = message;
    statusBanner.classList.remove("is-ok", "is-error");
    if (tone === "ok") statusBanner.classList.add("is-ok");
    if (tone === "error") statusBanner.classList.add("is-error");
  }

  function setBusy(busy) {
    demoBtn.disabled = busy;
    uploadBtn.disabled = busy;
  }

  const MARKER_META = {
    person: { color: "#d55e00", symbol: "\u25cf", label: "Person" },
    vehicle: { color: "#b45309", symbol: "\u25a0", label: "Vehicle" },
    building: { color: "#009e73", symbol: "\u25a1", label: "Building" },
    damaged_building: { color: "#991b1b", symbol: "\u25b2", label: "Damaged Building" },
    blocked_road: { color: "#cc79a7", symbol: "\u2716", label: "Blocked Road" },
    flooded_area: { color: "#0072b2", symbol: "\u25c6", label: "Flooded Area" },
    debris: { color: "#6b7280", symbol: "\u2736", label: "Debris" },
  };

  function makeSymbolIcon(symbol, bgColor, ariaLabel) {
    if (typeof L === "undefined") return null;
    const html = `<span class="map-marker-badge" style="background:${escapeHtml(bgColor)}" title="${escapeHtml(ariaLabel)}">${escapeHtml(symbol)}</span>`;
    return L.divIcon({
      className: "",
      html,
      iconSize: [24, 24],
      iconAnchor: [12, 12],
    });
  }

  function initMap(centerLat = 13.0827, centerLon = 80.2707) {
    const mapContainer = document.getElementById("map");
    if (typeof L === "undefined") {
      renderOfflineSvgMap(mapContainer, latestResult);
      return;
    }
    if (!mapInstance) {
      mapInstance = L.map("map", { zoomControl: true }).setView([centerLat, centerLon], 16);
      L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
        maxZoom: 19,
        attribution: "&copy; OpenStreetMap contributors",
      }).addTo(mapInstance);
      detectionsLayer = L.layerGroup().addTo(mapInstance);
      roadsLayer = L.layerGroup().addTo(mapInstance);
      routesLayer = L.layerGroup().addTo(mapInstance);
    } else {
      mapInstance.setView([centerLat, centerLon], 16);
    }
  }

  function renderOfflineSvgMap(container, result) {
    container.replaceChildren();
    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", "0 0 800 420");
    svg.setAttribute("width", "100%");
    svg.setAttribute("height", "100%");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "Offline tactical disaster vector map");

    const bg = document.createElementNS(svgNS, "rect");
    bg.setAttribute("width", "800");
    bg.setAttribute("height", "420");
    bg.setAttribute("fill", "#e2e8f0");
    svg.appendChild(bg);

    if (!result) {
      const txt = document.createElementNS(svgNS, "text");
      txt.setAttribute("x", "400");
      txt.setAttribute("y", "210");
      txt.setAttribute("text-anchor", "middle");
      txt.setAttribute("fill", "#0f172a");
      txt.textContent = "Offline Vector Map Ready - Run pipeline to visualize detections and routes.";
      svg.appendChild(txt);
      container.appendChild(svg);
      return;
    }

    const cLat = result.geo_context.center.lat;
    const cLon = result.geo_context.center.lon;
    const project = (lat, lon) => [400 + (lon - cLon) * 90000, 210 - (lat - cLat) * 90000];

    if (toggleRoads.checked) {
      result.geo_context.road_segments.forEach((seg) => {
        const [x1, y1] = project(seg.start_coord.lat, seg.start_coord.lon);
        const [x2, y2] = project(seg.end_coord.lat, seg.end_coord.lon);
        const line = document.createElementNS(svgNS, "line");
        line.setAttribute("x1", x1);
        line.setAttribute("y1", y1);
        line.setAttribute("x2", x2);
        line.setAttribute("y2", y2);
        line.setAttribute("stroke", seg.condition === "open" ? "#475569" : "#991b1b");
        line.setAttribute("stroke-width", "4");
        if (seg.condition !== "open") line.setAttribute("stroke-dasharray", "6 4");
        svg.appendChild(line);
      });
    }

    if (toggleRoutes.checked) {
      result.response_plan.recommendations.forEach((rec) => {
        if (rec.route_coords.length < 2) return;
        const pts = rec.route_coords.map((p) => project(p.lat, p.lon).join(",")).join(" ");
        const poly = document.createElementNS(svgNS, "polyline");
        poly.setAttribute("points", pts);
        poly.setAttribute("fill", "none");
        poly.setAttribute("stroke", "#1d4ed8");
        poly.setAttribute("stroke-width", "5");
        svg.appendChild(poly);
      });
    }

    if (toggleDetections.checked) {
      result.detections.slice(0, 80).forEach((det) => {
        const [cx, cy] = project(det.lat, det.lon);
        const meta = MARKER_META[det.object_class] || MARKER_META.debris;
        const circle = document.createElementNS(svgNS, "circle");
        circle.setAttribute("cx", cx);
        circle.setAttribute("cy", cy);
        circle.setAttribute("r", "6");
        circle.setAttribute("fill", meta.color);
        circle.setAttribute("stroke", "#ffffff");
        circle.setAttribute("stroke-width", "1.5");
        svg.appendChild(circle);
      });
    }
    container.appendChild(svg);
  }

  function renderMapLayers(result) {
    if (!result) return;
    initMap(result.geo_context.center.lat, result.geo_context.center.lon);
    if (typeof L === "undefined" || !mapInstance) return;

    detectionsLayer.clearLayers();
    roadsLayer.clearLayers();
    routesLayer.clearLayers();

    if (toggleRoads.checked) {
      result.geo_context.road_segments.forEach((seg) => {
        const isOpen = seg.condition === "open";
        const color = isOpen ? "#475569" : seg.condition === "flooded" ? "#0072b2" : "#991b1b";
        const poly = L.polyline(
          [
            [seg.start_coord.lat, seg.start_coord.lon],
            [seg.end_coord.lat, seg.end_coord.lon],
          ],
          {
            color,
            weight: isOpen ? 4 : 5,
            dashArray: isOpen ? null : "8, 6",
            opacity: 0.85,
          }
        );
        poly.bindPopup(
          `<strong>${escapeHtml(seg.name)}</strong><br/>Condition: ${escapeHtml(seg.condition)}<br/>Length: ${escapeHtml(seg.length_m)} m`
        );
        poly.addTo(roadsLayer);
      });

      result.geo_context.facilities.forEach((fac) => {
        const icon = makeSymbolIcon("\u271a", "#009e73", fac.name);
        L.marker([fac.coord.lat, fac.coord.lon], { icon })
          .bindPopup(
            `<strong>${escapeHtml(fac.name)}</strong><br/>Type: ${escapeHtml(fac.facility_type)}<br/>Capacity: ${escapeHtml(fac.capacity)}`
          )
          .addTo(roadsLayer);
      });

      result.geo_context.population_zones.forEach((zone) => {
        L.circle([zone.coord.lat, zone.coord.lon], {
          radius: 45,
          color: "#b45309",
          fillColor: "#fef3c7",
          fillOpacity: 0.28,
          weight: 2,
          dashArray: "4, 4",
        })
          .bindPopup(
            `<strong>${escapeHtml(zone.name)}</strong><br/>Population: ${escapeHtml(zone.estimated_population)}<br/>Vulnerability: ${escapeHtml(zone.vulnerability_index)}`
          )
          .addTo(roadsLayer);
      });
    }

    if (toggleRoutes.checked) {
      result.response_plan.recommendations.forEach((rec) => {
        if (!rec.route_coords || rec.route_coords.length < 2) return;
        const latlngs = rec.route_coords.map((pt) => [pt.lat, pt.lon]);
        L.polyline(latlngs, {
          color: "#1d4ed8",
          weight: 5,
          opacity: 0.9,
        })
          .bindPopup(
            `<strong>Priority #${escapeHtml(rec.priority_rank)}: ${escapeHtml(rec.resource_name)}</strong><br/>Target: ${escapeHtml(rec.target_zone_name)}<br/>ETA: ${escapeHtml(rec.eta_minutes)} min`
          )
          .addTo(routesLayer);
      });
    }

    if (toggleDetections.checked) {
      const seenFrameZeroOrLatest = result.detections.slice(0, 180);
      seenFrameZeroOrLatest.forEach((det) => {
        const meta = MARKER_META[det.object_class] || MARKER_META.debris;
        const icon = makeSymbolIcon(meta.symbol, meta.color, meta.label);
        L.marker([det.lat, det.lon], { icon })
          .bindPopup(
            `<strong>${escapeHtml(meta.label)}</strong> (${escapeHtml(det.damage_level)})<br/>Confidence: ${escapeHtml(det.confidence)}<br/>Frame: ${escapeHtml(det.frame_index)}<br/>Coords: ${escapeHtml(det.lat.toFixed(6))}, ${escapeHtml(det.lon.toFixed(6))}`
          )
          .addTo(detectionsLayer);
      });
    }
  }

  function renderMetricsAndEval(result) {
    metricFrames.textContent = `${result.frames_processed} / ${result.frames_total}`;
    metricDetections.textContent = String(result.detections.length);
    const ev = result.georef_eval;
    metricGeoError.textContent = `${ev.mean_error_m.toFixed(2)} m (${ev.passed ? "PASS" : "FAIL"})`;
    metricRecs.textContent = String(result.response_plan.recommendations.length);

    evalContent.replaceChildren();
    const ul = document.createElement("ul");
    ul.className = "eval-list";
    const rows = [
      ["Status vs 10 m Target", ev.passed ? "PASS (within <= 10 m)" : "FAIL (> 10 m)"],
      ["Matched / Ground Truth", `${ev.total_matched} / ${ev.total_ground_truth}`],
      ["Mean Positional Error", `${ev.mean_error_m.toFixed(3)} m`],
      ["Median Positional Error", `${ev.median_error_m.toFixed(3)} m`],
      ["Max Positional Error", `${ev.max_error_m.toFixed(3)} m`],
      ["RMSE", `${ev.rmse_m.toFixed(3)} m`],
      ["Detector Backend", result.detector_used],
      ["Reasoning Backend", result.reasoning_backend],
    ];
    rows.forEach(([k, v]) => {
      const li = document.createElement("li");
      const strong = document.createElement("strong");
      strong.textContent = `${k}: `;
      li.appendChild(strong);
      li.appendChild(document.createTextNode(v));
      ul.appendChild(li);
    });
    evalContent.appendChild(ul);

    const note = document.createElement("p");
    note.className = "help-text";
    note.textContent = ev.assumptions.join(" ");
    evalContent.appendChild(note);
  }

  function renderArtifacts(artifacts) {
    artifactsList.replaceChildren();
    const links = [
      ["Detections GeoJSON", artifacts.geojson_url],
      ["Detections CSV (formula-safe)", artifacts.csv_url],
      ["Annotated UAV Video", artifacts.annotated_video_url],
      ["Recommendations JSON", artifacts.recommendations_url],
      ["Georeference Evaluation JSON", artifacts.eval_report_url],
    ];
    links.forEach(([label, url]) => {
      const li = document.createElement("li");
      const a = document.createElement("a");
      a.href = url;
      a.textContent = label;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      li.appendChild(a);
      artifactsList.appendChild(li);
    });

    annotatedVideo.src = artifacts.annotated_video_url;
    videoWrap.classList.remove("hidden");
  }

  function renderRecommendations(plan) {
    execSummary.textContent = plan.executive_summary;
    recsTbody.replaceChildren();

    if (!plan.recommendations.length) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 6;
      td.className = "empty-cell";
      td.textContent = "No dispatch recommendations generated.";
      tr.appendChild(td);
      recsTbody.appendChild(tr);
      return;
    }

    plan.recommendations.forEach((rec) => {
      const tr = document.createElement("tr");
      const cells = [
        `#${rec.priority_rank}`,
        `${rec.resource_name} (${rec.resource_type})`,
        rec.target_zone_name,
        rec.route_nodes.join(" -> "),
        `${rec.eta_minutes.toFixed(1)} min (${rec.distance_m.toFixed(0)} m)`,
        rec.why,
      ];
      cells.forEach((val) => {
        const td = document.createElement("td");
        td.textContent = val;
        tr.appendChild(td);
      });
      recsTbody.appendChild(tr);
    });
  }

  function renderAgents(result) {
    agentsGrid.replaceChildren();
    const cards = [
      {
        title: "1. ImageInterpreterAgent",
        body: `${result.image_report.confidence_summary} ${result.image_report.key_observations.join(" ")}`,
      },
      {
        title: "2. DamageAnalystAgent",
        body: `Overall severity: ${result.damage_report.overall_severity}. ${result.damage_report.narrative}`,
      },
      {
        title: "3. SpatialReasonerAgent",
        body: result.spatial_report.spatial_summary,
      },
      {
        title: "4. PrioritiserAgent",
        body: `${result.prioritisation_report.triage_rationale} Top zone: ${
          result.prioritisation_report.prioritised_zones[0]?.zone_name || "N/A"
        }`,
      },
      {
        title: "5. ResponsePlannerAgent",
        body: result.response_plan.executive_summary,
      },
    ];
    cards.forEach((card) => {
      const box = document.createElement("article");
      box.className = "agent-box";
      const h3 = document.createElement("h3");
      h3.textContent = card.title;
      const p = document.createElement("p");
      p.textContent = card.body;
      box.appendChild(h3);
      box.appendChild(p);
      agentsGrid.appendChild(box);
    });
  }

  function applyResult(result) {
    latestResult = result;
    renderMetricsAndEval(result);
    renderArtifacts(result.artifacts);
    renderRecommendations(result.response_plan);
    renderAgents(result);
    renderMapLayers(result);
  }

  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error("Health check failed");
      const data = await res.json();
      backendBadge.textContent = data.gemini_configured
        ? "Gemini API Active"
        : "Deterministic Fallback Mode (No GEMINI_API_KEY)";
      backendBadge.className = data.gemini_configured ? "badge badge-ok" : "badge badge-warn";
    } catch {
      backendBadge.textContent = "Backend Unreachable";
      backendBadge.className = "badge badge-warn";
    }
  }

  demoBtn.addEventListener("click", async () => {
    setBusy(true);
    setStatus("Running synthetic UAV mission pipeline (ingest, detect, georeference, 5 agents, export)...");
    try {
      const res = await fetch("/api/demo/run", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Demo execution failed");
      applyResult(data);
      setStatus(
        `Completed run ${data.run_id}: ${data.detections.length} detections georeferenced with mean error ${data.georef_eval.mean_error_m.toFixed(2)} m.`,
        "ok"
      );
    } catch (err) {
      setStatus(`Error: ${err.message}`, "error");
    } finally {
      setBusy(false);
    }
  });

  uploadForm.addEventListener("submit", async (evt) => {
    evt.preventDefault();
    const videoFile = document.getElementById("video-input").files[0];
    const metaFile = document.getElementById("metadata-input").files[0];
    if (!videoFile || !metaFile) {
      setStatus("Please select both a UAV video file and a mission JSON metadata file.", "error");
      return;
    }

    setBusy(true);
    setStatus("Validating uploads and running disaster assessment pipeline...");
    try {
      const formData = new FormData();
      formData.append("video", videoFile);
      formData.append("metadata", metaFile);

      const res = await fetch("/api/assess", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Mission assessment failed");
      applyResult(data);
      setStatus(`Mission ${data.mission_id} assessed successfully (run ${data.run_id}).`, "ok");
    } catch (err) {
      setStatus(`Upload assessment error: ${err.message}`, "error");
    } finally {
      setBusy(false);
    }
  });

  [toggleDetections, toggleRoads, toggleRoutes].forEach((checkbox) => {
    checkbox.addEventListener("change", () => {
      if (latestResult) renderMapLayers(latestResult);
    });
  });

  initMap();
  checkHealth();
})();
