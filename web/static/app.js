/**
 * CONVRAIN — rain-nowcast HUD controller
 */

(function () {
  "use strict";

  // --------------------------------------------------------------------------
  // Application State
  // --------------------------------------------------------------------------
  const state = {
    scans: [],
    currentScanIndex: 0,
    currentStamp: null,
    scanData: null,
    selectedTrackId: null,
    selectedPoint: null,
    isPlaying: false,
    playIntervalId: null,
    playSpeedMs: 1800,
    layers: {
      footprints: true,
      parallax: true,
      motion: true,
      rawSatellite: false,
      warningOnly: false,
      compareParallax: false,
    },
    pollId: null,
    initialLockDone: false,
    lastStampsKey: "",
  };

  // --------------------------------------------------------------------------
  // DOM References
  // --------------------------------------------------------------------------
  const dom = {
    // Top telemetry bar
    dataStatus: document.getElementById("data-status"),
    dataStatusText: document.getElementById("data-status-text"),
    telScanTime: document.getElementById("tel-scan-time"),
    telLatency: document.getElementById("tel-latency"),
    telActiveCells: document.getElementById("tel-active-cells"),
    telWarnings: document.getElementById("tel-warnings"),
    btnOpenTelemetry: document.getElementById("btn-open-telemetry"),
    btnThemeToggle: document.getElementById("btn-theme-toggle"),

    // Map & search
    mapContainer: document.getElementById("map"),
    searchForm: document.getElementById("search-form"),
    coordSearchInput: document.getElementById("coord-search-input"),
    searchMsg: document.getElementById("search-msg"),
    btnMyGps: document.getElementById("btn-my-gps"),
    presetChips: document.querySelectorAll(".preset-location-chips .chip"),

    // App state card
    appState: document.getElementById("app-state"),
    appStateTitle: document.getElementById("app-state-title"),
    appStateDesc: document.getElementById("app-state-desc"),
    btnRetry: document.getElementById("btn-retry"),

    // Layer panel
    btnZoomIn: document.getElementById("btn-zoom-in"),
    btnZoomOut: document.getElementById("btn-zoom-out"),
    btnLayerFootprints: document.getElementById("btn-layer-footprints"),
    btnLayerParallax: document.getElementById("btn-layer-parallax"),
    btnLayerMotion: document.getElementById("btn-layer-motion"),
    btnFilterWarning: document.getElementById("btn-filter-warning"),
    btnCompareParallax: document.getElementById("btn-compare-parallax"),

    // Inspector drawer
    inspectorDrawer: document.getElementById("inspector-drawer"),
    btnCloseInspector: document.getElementById("btn-close-inspector"),
    inspCoordVal: document.getElementById("insp-coord-val"),
    inspError: document.getElementById("insp-error"),
    inspStatusBadge: document.getElementById("insp-status-badge"),
    inspConfBadge: document.getElementById("insp-conf-badge"),
    inspHeadline: document.getElementById("insp-headline"),
    inspConfBar: document.getElementById("insp-conf-bar"),
    inspEtaSub: document.getElementById("insp-eta-sub"),
    inspTrackId: document.getElementById("insp-track-id"),
    inspParallaxTag: document.getElementById("insp-parallax-tag"),
    inspShiftDesc: document.getElementById("insp-shift-desc"),
    inspTbMin: document.getElementById("insp-tb-min"),
    inspTbC: document.getElementById("insp-tb-c"),
    inspCoolingRate: document.getElementById("insp-cooling-rate"),
    inspAreaGrowth: document.getElementById("insp-area-growth"),
    inspAreaTotal: document.getElementById("insp-area-total"),
    inspVelocity: document.getElementById("insp-velocity"),
    inspDirection: document.getElementById("insp-direction"),
    inspDirDeg: document.getElementById("insp-dir-deg"),
    microChartSvg: document.getElementById("micro-chart-svg"),
    chartTimeStart: document.getElementById("chart-time-start"),
    chartTimeEnd: document.getElementById("chart-time-end"),
    btnExportCsv: document.getElementById("btn-export-csv"),

    // Timeline dock
    btnTimelinePrev: document.getElementById("btn-timeline-prev"),
    btnTimelinePlay: document.getElementById("btn-timeline-play"),
    btnTimelineNext: document.getElementById("btn-timeline-next"),
    timelineScrubber: document.getElementById("timeline-scrubber"),
    sliderStampDisplay: document.getElementById("slider-stamp-display"),
    sliderStepDesc: document.getElementById("slider-step-desc"),
    sliderModeBadge: document.getElementById("slider-mode-badge"),
    lblNowMarker: document.getElementById("lbl-now-marker"),
    speedButtons: document.querySelectorAll(".speed-btn"),

    // Pipeline modal
    missionControlModal: document.getElementById("mission-control-modal"),
    btnCloseModal: document.getElementById("btn-close-modal"),
    modalTotalLatency: document.getElementById("modal-total-latency"),
    modalActiveTracks: document.getElementById("modal-active-tracks"),
    modalOnsetWarnings: document.getElementById("modal-onset-warnings"),
    modalBoundaryStatus: document.getElementById("modal-boundary-status"),
    stagesBarsContainer: document.getElementById("stages-bars-container"),
    boundaryLogTerminal: document.getElementById("boundary-log-terminal"),
  };

  // --------------------------------------------------------------------------
  // Map Engine (Leaflet with Deep Obsidian Tiles)
  // --------------------------------------------------------------------------
  let map;
  let layerFootprints = L.layerGroup();
  let layerRawFootprints = L.layerGroup();
  let layerParallaxVectors = L.layerGroup();
  let layerMotionVectors = L.layerGroup();
  let layerReticle = L.layerGroup();

  const baseMapTiles = {
    dark: {
      base: "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
      labels: "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
    },
    light: {
      base: "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
      labels: "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
    },
  };
  let baseMapLayer = null;
  let labelLayer = null;

  function initialTheme() {
    return document.documentElement.dataset.theme === "light" ? "light" : "dark";
  }

  function setBaseMap(theme) {
    if (!map) return;
    if (baseMapLayer) map.removeLayer(baseMapLayer);
    if (labelLayer) map.removeLayer(labelLayer);
    const tiles = baseMapTiles[theme] || baseMapTiles.dark;
    baseMapLayer = L.tileLayer(tiles.base, { maxZoom: 16 }).addTo(map);
    labelLayer = L.tileLayer(tiles.labels, { pane: "labelsPane", maxZoom: 16 }).addTo(map);
  }

  function applyTheme(theme) {
    const light = theme === "light";
    document.documentElement.dataset.theme = light ? "light" : "dark";
    dom.btnThemeToggle.setAttribute("aria-pressed", String(light));
    dom.btnThemeToggle.setAttribute("aria-label", light ? "สลับเป็นธีมมืด" : "สลับเป็นธีมสว่าง");
    document.querySelector('meta[name="theme-color"]').content = light ? "#F2EEE7" : "#101110";
    setBaseMap(light ? "light" : "dark");
  }

  function initMap() {
    map = L.map("map", {
      center: [14.5, 101.0],
      zoom: 7,
      minZoom: 4,
      maxZoom: 16,
      zoomControl: false,
      attributionControl: false,
      preferCanvas: true,
    });

    // Create high-z-index pane for crisp labels and city names
    map.createPane("labelsPane");
    // Above weather overlays, below markers and tooltips.
    map.getPane("labelsPane").style.zIndex = "450";
    map.getPane("labelsPane").style.pointerEvents = "none";

    setBaseMap(initialTheme());

    // Add layer groups to map
    layerRawFootprints.addTo(map);
    layerParallaxVectors.addTo(map);
    layerFootprints.addTo(map);
    layerMotionVectors.addTo(map);
    layerReticle.addTo(map);

    // Ensure map tiles calculate correct container dimensions
    setTimeout(() => {
      if (map) map.invalidateSize();
    }, 150);

    // Map Click -> Trigger Pinpoint Nowcast Reticle
    map.on("click", (e) => {
      const lat = parseFloat(e.latlng.lat.toFixed(4));
      const lon = parseFloat(e.latlng.lng.toFixed(4));
      lockTargetReticle(lat, lon);
    });
  }

  // --------------------------------------------------------------------------
  // SpaceX Target Reticle & Concentric Risk Rings
  // --------------------------------------------------------------------------
  function lockTargetReticle(lat, lon, { focusInspector = true, openPanel = true } = {}) {
    state.selectedPoint = { lat, lon };
    dom.coordSearchInput.value = `${lat}, ${lon}`;
    dom.inspCoordVal.textContent = `LAT: ${lat} | LON: ${lon}`;

    layerReticle.clearLayers();

    // 1. Concentric Risk Rings (5 km and 10 km)
    const ring5km = L.circle([lat, lon], {
      radius: 5000,
      color: "rgba(222, 122, 94, 0.6)",
      weight: 1,
      dashArray: "4, 6",
      fill: true,
      fillColor: "rgba(222, 122, 94, 0.08)",
      interactive: false,
    });

    const ring10km = L.circle([lat, lon], {
      radius: 10000,
      color: "rgba(201, 168, 124, 0.45)",
      weight: 1,
      dashArray: "6, 8",
      fill: true,
      fillColor: "rgba(201, 168, 124, 0.04)",
      interactive: false,
    });

    ring5km.addTo(layerReticle);
    ring10km.addTo(layerReticle);

    // 2. Locked Reticle Marker (tap/Enter reopens the point forecast)
    const reticleHtml = `
      <div class="spacex-reticle-container">
        <div class="reticle-outer-ring"></div>
        <div class="reticle-inner-ring"></div>
        <div class="reticle-crosshair-h"></div>
        <div class="reticle-crosshair-v"></div>
        <div class="reticle-center-dot"></div>
        <div class="reticle-risk-label">LOCK [${lat}, ${lon}]</div>
      </div>
    `;

    const reticleIcon = L.divIcon({
      className: "custom-reticle-icon",
      html: reticleHtml,
      iconSize: [90, 90],
      iconAnchor: [45, 45],
    });

    const marker = L.marker([lat, lon], {
      icon: reticleIcon,
      bubblingMouseEvents: false,
      keyboard: true,
    }).addTo(layerReticle);
    const markerEl = marker.getElement();
    if (markerEl) markerEl.setAttribute("aria-label", "จุดล็อกเป้า เปิดพยากรณ์เฉพาะจุด");

    marker.on("click", (e) => {
      L.DomEvent.stopPropagation(e);
      fetchPointNowcast(lat, lon, { open: true, focus: true });
    });

    // 3. Trigger Point Nowcast API Call
    fetchPointNowcast(lat, lon, { open: openPanel, focus: focusInspector });
  }

  // --------------------------------------------------------------------------
  // Data Fetching: Point Nowcast & Inspector Drawer
  // --------------------------------------------------------------------------
  let inspectorReturnFocus = null;

  function isCompactLayout() {
    return window.matchMedia("(max-width: 960px)").matches;
  }

  function openInspector(moveFocus = false) {
    dom.inspectorDrawer.classList.add("open");
    dom.inspectorDrawer.setAttribute("aria-hidden", "false");
    if (moveFocus) {
      const active = document.activeElement;
      if (active && active !== document.body && !dom.inspectorDrawer.contains(active)) {
        inspectorReturnFocus = active;
      }
      dom.btnCloseInspector.focus();
    }
  }

  function closeInspector() {
    if (!dom.inspectorDrawer.classList.contains("open")) return;
    dom.inspectorDrawer.classList.remove("open");
    dom.inspectorDrawer.setAttribute("aria-hidden", "true");
    const trigger = inspectorReturnFocus;
    inspectorReturnFocus = null;
    if (trigger && trigger !== document.body && trigger.isConnected) {
      trigger.focus();
    } else if (dom.inspectorDrawer.contains(document.activeElement)) {
      document.activeElement.blur();
    }
  }

  function clearInspectorData() {
    state.selectedTrackId = null;
    dom.inspParallaxTag.hidden = true;
    dom.btnExportCsv.disabled = true;
    [
      dom.inspConfBadge, dom.inspEtaSub, dom.inspTrackId, dom.inspShiftDesc,
      dom.inspTbMin, dom.inspTbC, dom.inspCoolingRate, dom.inspAreaGrowth,
      dom.inspAreaTotal, dom.inspVelocity, dom.inspDirection, dom.inspDirDeg,
    ].forEach((el) => { el.textContent = "—"; });
    dom.inspStatusBadge.className = "status-pill";
    dom.inspStatusBadge.textContent = "—";
    dom.inspHeadline.textContent = "—";
    dom.inspConfBar.style.width = "0%";
    dom.inspCoolingRate.dataset.tone = "";
    dom.microChartSvg.innerHTML = "";
    dom.chartTimeStart.textContent = "—";
    dom.chartTimeEnd.textContent = "—";
  }

  async function fetchPointNowcast(lat, lon, { open = true, focus = false } = {}) {
    try {
      const stampParam = state.currentStamp ? `&stamp=${state.currentStamp}` : "";
      const res = await fetch(`/api/nowcast/point?lat=${lat}&lon=${lon}${stampParam}`);
      if (!res.ok) throw new Error(`Point nowcast failed (${res.status})`);
      const data = await res.json();
      dom.inspError.hidden = true;
      renderInspector(data);
      if (open) openInspector(focus);
    } catch (err) {
      console.error("[Nowcast] Error:", err);
      clearInspectorData();
      dom.inspError.textContent = "พยากรณ์จุดนี้ไม่สำเร็จ ตรวจการเชื่อมต่อแล้วลองล็อกจุดอีกครั้ง";
      dom.inspError.hidden = false;
      if (open) openInspector(focus);
    }
  }

  function renderInspector(data) {

    // Status & Severity Badge
    const severity = data.severity || "NORMAL";
    dom.inspStatusBadge.className = "status-pill";
    if (severity === "CRIMSON_WARNING") {
      dom.inspStatusBadge.classList.add("status-warning");
      dom.inspStatusBadge.textContent = "เตือนฝนเริ่มตก";
      dom.inspConfBar.dataset.state = "warn";
    } else if (severity === "CONVECTIVE_WATCH" || severity === "DEVELOPING") {
      dom.inspStatusBadge.classList.add("status-watch");
      dom.inspStatusBadge.textContent = "เฝ้าระวังกลุ่มเมฆ";
      dom.inspConfBar.dataset.state = "watch";
    } else {
      dom.inspStatusBadge.classList.add("status-clear");
      dom.inspStatusBadge.textContent = "อากาศปลอดภัย";
      dom.inspConfBar.dataset.state = "clear";
    }

    // Headline & Confidence
    const conf = Math.max(0, Math.min(100, Number(data.confidence_score) || 0));
    dom.inspHeadline.textContent = data.headline || "ตรวจวัดสภาพอากาศสำเร็จ";
    dom.inspConfBadge.textContent = `ความมั่นใจ ${conf}%`;
    dom.inspConfBar.style.width = `${conf}%`;

    const distText = data.distance_km != null ? ` | ห่างจากแกนเมฆ ${data.distance_km} กม.` : "";
    dom.inspEtaSub.textContent = `เวลาท้องถิ่น ${data.eta_time_thai} (${data.eta_time_utc})${distText}`;

    // Track Physics & Parallax Badge
    const track = data.track;
    if (track) {
      state.selectedTrackId = track.object_id;
      dom.inspParallaxTag.hidden = false;
      dom.inspTrackId.textContent = `Track ID: ${track.track_id || track.object_id}`;
      dom.inspShiftDesc.textContent = "ปรับแก้พิกัดตกกระทบพื้นดิน: ";
      const shiftStrong = document.createElement("strong");
      shiftStrong.textContent = `${track.parallax_shift_km} กม. ${track.parallax_bearing}`;
      dom.inspShiftDesc.append(shiftStrong, " (True Ground Footprint)");

      dom.inspTbMin.textContent = `${track.min_bt} K`;
      dom.inspTbC.textContent = `(${track.min_bt_c} °C)`;
      dom.inspCoolingRate.textContent = `${track.cooling_rate} K/min`;
      dom.inspCoolingRate.dataset.tone = track.cooling_rate < 0 ? "warn" : "";
      dom.inspAreaGrowth.textContent = `${track.area_growth >= 0 ? "+" : ""}${track.area_growth} km²`;
      dom.inspAreaTotal.textContent = `${track.area_km2} km²`;
      dom.inspVelocity.textContent = `${track.speed_kmh} กม./ชม.`;
      dom.inspDirection.textContent = track.compass_dir;
      dom.inspDirDeg.textContent = `${track.direction_deg}° (${track.compass_thai || track.compass_dir})`;
    } else {
      state.selectedTrackId = null;
      dom.inspParallaxTag.hidden = true;
      dom.inspTrackId.textContent = "Track ID: —";
      dom.inspShiftDesc.textContent = "ไม่พบกลุ่มเมฆพาความร้อนในรัศมีเฝ้าระวัง 45 กม.";
      dom.inspTbMin.textContent = "—";
      dom.inspTbC.textContent = "—";
      dom.inspCoolingRate.textContent = "—";
      dom.inspCoolingRate.dataset.tone = "";
      dom.inspAreaGrowth.textContent = "—";
      dom.inspAreaTotal.textContent = "—";
      dom.inspVelocity.textContent = "—";
      dom.inspDirection.textContent = "—";
      dom.inspDirDeg.textContent = "—";
    }

    dom.btnExportCsv.disabled = !state.selectedTrackId;

    // Render Micro-Timeseries Chart
    renderMicroTimeseries(data.track_history || []);
  }

  // --------------------------------------------------------------------------
  // Micro-Timeseries SVG Chart (Tb vs Onset Probability)
  // --------------------------------------------------------------------------
  function renderMicroTimeseries(history) {
    const svg = dom.microChartSvg;
    const mono = "'JetBrains Mono', monospace";

    if (!history || history.length < 2) {
      svg.innerHTML = `
        <text x="190" y="80" text-anchor="middle" class="chart-label" font-size="12" font-family="${mono}">
          ไม่มีข้อมูลย้อนหลังพอสำหรับพล็อตกราฟ
        </text>
      `;
      dom.chartTimeStart.textContent = "—";
      dom.chartTimeEnd.textContent = "—";
      return;
    }

    const n = history.length;
    dom.chartTimeStart.textContent = history[0].time_short;
    dom.chartTimeEnd.textContent = history[n - 1].time_short;

    const width = 380;
    const height = 150;
    const padL = 38;
    const padR = 38;
    const padT = 16;
    const padB = 16;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    // Tb: 195 K to 275 K, cold on top
    const getY_Tb = (tb) => padT + ((tb - 195) / (275 - 195)) * plotH;
    // Onset probability: 0% to 100%, high on top
    const getY_Prob = (p) => padT + (1.0 - p / 100.0) * plotH;
    const getX = (idx) => padL + (idx / (n - 1)) * plotW;

    let html = `
      <line x1="${padL}" y1="${padT}" x2="${width - padR}" y2="${padT}" class="chart-grid" stroke-width="1" />
      <line x1="${padL}" y1="${padT + plotH / 2}" x2="${width - padR}" y2="${padT + plotH / 2}" class="chart-grid" stroke-width="1" />
      <line x1="${padL}" y1="${padT + plotH}" x2="${width - padR}" y2="${padT + plotH}" class="chart-grid" stroke-width="1" />
      <text x="${padL - 6}" y="${getY_Tb(200) + 4}" text-anchor="end" class="chart-label" font-size="12" font-family="${mono}">200K</text>
      <text x="${padL - 6}" y="${getY_Tb(260) + 4}" text-anchor="end" class="chart-label" font-size="12" font-family="${mono}">260K</text>
    `;

    const y50 = getY_Prob(50);
    html += `
      <line x1="${padL}" y1="${y50}" x2="${width - padR}" y2="${y50}" class="chart-threshold-line" stroke-width="1" stroke-dasharray="4 4" />
      <text x="${width - padR}" y="${y50 - 6}" text-anchor="end" class="chart-threshold-label" font-size="12" font-family="${mono}">โอกาส 50%</text>
    `;

    let dTb = "";
    let dProb = "";
    history.forEach((pt, idx) => {
      const x = getX(idx).toFixed(1);
      const yTb = getY_Tb(pt.min_bt).toFixed(1);
      const yProb = getY_Prob(pt.onset_prob).toFixed(1);
      if (idx === 0) {
        dTb += `M ${x} ${yTb}`;
        dProb += `M ${x} ${yProb}`;
      } else {
        dTb += ` L ${x} ${yTb}`;
        dProb += ` L ${x} ${yProb}`;
      }
    });

    html += `
      <path d="${dTb}" fill="none" class="chart-tb" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" />
      <path d="${dProb}" fill="none" class="chart-prob" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" />
    `;

    history.forEach((pt, idx) => {
      const x = getX(idx).toFixed(1);
      html += `
        <circle cx="${x}" cy="${getY_Tb(pt.min_bt).toFixed(1)}" r="3" class="chart-dot-tb" stroke-width="1.5" />
        <circle cx="${x}" cy="${getY_Prob(pt.onset_prob).toFixed(1)}" r="3" class="chart-dot-prob" stroke-width="1.5" />
      `;
    });

    svg.innerHTML = html;
  }

  // =====================================================================
  // Chaikin's Corner Cutting Algorithm for Natural Organic Cloud Contours
  // =====================================================================
  function chaikinSmoothRing(ring, iterations = 2) {
    if (!ring || ring.length < 3) return ring;
    let current = ring;
    const isClosed = (
      Math.abs(current[0][0] - current[current.length - 1][0]) < 1e-6 &&
      Math.abs(current[0][1] - current[current.length - 1][1]) < 1e-6
    );
    let pts = isClosed ? current.slice(0, -1) : current.slice();
    if (pts.length < 3) return ring;

    for (let it = 0; it < iterations; it++) {
      const smoothed = [];
      const len = pts.length;
      for (let i = 0; i < len; i++) {
        const p0 = pts[i];
        const p1 = pts[(i + 1) % len];
        smoothed.push([
          0.75 * p0[0] + 0.25 * p1[0],
          0.75 * p0[1] + 0.25 * p1[1],
        ]);
        smoothed.push([
          0.25 * p0[0] + 0.75 * p1[0],
          0.25 * p0[1] + 0.75 * p1[1],
        ]);
      }
      pts = smoothed;
    }
    if (isClosed) {
      pts.push([pts[0][0], pts[0][1]]);
    }
    return pts;
  }

  function smoothGeometry(geom, iterations = 2) {
    if (!geom || !geom.coordinates) return geom;
    if (geom.type === "Polygon") {
      return {
        type: "Polygon",
        coordinates: geom.coordinates.map((ring) => chaikinSmoothRing(ring, iterations)),
      };
    } else if (geom.type === "MultiPolygon") {
      return {
        type: "MultiPolygon",
        coordinates: geom.coordinates.map((poly) =>
          poly.map((ring) => chaikinSmoothRing(ring, iterations))
        ),
      };
    }
    return geom;
  }

  // --------------------------------------------------------------------------
  // Map Layer Rendering: Footprints, Parallax Vectors, Motion
  // --------------------------------------------------------------------------
  function renderMapLayers(data) {
    layerFootprints.clearLayers();
    layerRawFootprints.clearLayers();
    layerParallaxVectors.clearLayers();
    layerMotionVectors.clearLayers();

    if (!data) return;

    // 1. Ground Footprints Layer (True Ground Impact with Chaikin Smoothing)
    if (state.layers.footprints && data.footprints && data.footprints.features) {
      data.footprints.features.forEach((feat) => {
        const props = feat.properties;
        if (state.layers.warningOnly && !props.warning) {
          return;
        }

        // Earth Tone Color Spectrum based on temperature and warning
        let fillColor = "#4A6B82"; // Mineral River Slate
        let strokeColor = "#7E9AA8";
        let fillOpacity = 0.55;

        if (props.warning) {
          fillColor = "#DE7A5E"; // Burnt Terracotta
          strokeColor = "#F0A48E";
          fillOpacity = 0.68;
        } else if (props.min_bt < 210) {
          fillColor = "#8D4E5B"; // Clay Wine / Deep Plum
          strokeColor = "#D99B52"; // Warm Ochre
        } else if (props.min_bt < 230) {
          fillColor = "#6B5B75"; // Muted Slate Mauve
          strokeColor = "#8EAEBA"; // River Slate
        } else if (props.status === "developing") {
          fillColor = "#C98E4B"; // Sandstone Amber
          strokeColor = "#D99B52";
        }

        const smoothedFeat = {
          ...feat,
          geometry: smoothGeometry(feat.geometry, 2),
        };

        const geo = L.geoJSON(smoothedFeat, {
          style: {
            color: strokeColor,
            weight: props.warning ? 2 : 1.2,
            fillColor: fillColor,
            fillOpacity: fillOpacity,
            className: props.warning ? "footprint-warn" : "footprint",
          },
        });

        // Hover & Click interaction
        geo.on("click", (e) => {
          L.DomEvent.stopPropagation(e);
          lockTargetReticle(props.pc_lat, props.pc_lon);
        });

        geo.bindTooltip(
          `
          <div class="tooltip-title">${props.track_id}</div>
          <div class="tooltip-row"><span>อุณหภูมิยอดเมฆต่ำสุด</span> <strong>${props.min_bt} K (${props.min_bt_c} °C)</strong></div>
          <div class="tooltip-row"><span>อัตราเย็นลง</span> <strong>${props.cooling_rate} K/min</strong></div>
          <div class="tooltip-row"><span>แก้ Parallax</span> <strong>${props.parallax_shift_km} กม. ${props.parallax_bearing}</strong></div>
          <div class="tooltip-row"><span>โอกาสเกิดฝน</span> <strong>${Math.round(props.p30 * 100)}%</strong></div>
          `,
          { sticky: true, className: "hud-tooltip" }
        );

        geo.addTo(layerFootprints);
      });
    }

    // 2. Raw Satellite Footprints Layer (Dashed gray outline)
    if ((state.layers.rawSatellite || state.layers.compareParallax) && data.raw_footprints && data.raw_footprints.features) {
      data.raw_footprints.features.forEach((feat) => {
        const props = feat.properties;
        if (state.layers.warningOnly && !props.warning) return;

        const smoothedFeat = {
          ...feat,
          geometry: smoothGeometry(feat.geometry, 2),
        };

        L.geoJSON(smoothedFeat, {
          style: {
            color: "rgba(226, 218, 204, 0.45)",
            weight: 1.2,
            dashArray: "4, 5",
            fill: false,
            interactive: false,
          },
        }).addTo(layerRawFootprints);
      });
    }

    // 3. Parallax Displacement Vectors (River Slate line connecting raw -> corrected)
    if (state.layers.parallax && data.parallax_vectors && data.parallax_vectors.features) {
      data.parallax_vectors.features.forEach((feat) => {
        const props = feat.properties;
        const line = L.geoJSON(feat, {
          style: {
            color: "rgba(142, 174, 186, 0.75)",
            weight: 1.5,
            dashArray: "2, 3",
          },
        });

        line.bindTooltip(
          `${props.shift_km} กม. ${props.bearing}`,
          { sticky: true, className: "hud-tooltip" }
        );
        line.addTo(layerParallaxVectors);
      });
    }

    // 4. Motion Vector Trajectories (Warm Sandstone Arrows & Cones)
    if (state.layers.motion && data.motion_vectors && data.motion_vectors.features) {
      data.motion_vectors.features.forEach((feat) => {
        const props = feat.properties;
        L.geoJSON(feat, {
          style: {
            color: "rgba(201, 168, 124, 0.85)",
            weight: 1.8,
          },
        }).addTo(layerMotionVectors);
      });
    }
  }

  // --------------------------------------------------------------------------
  // Scan Loading & Telemetry Updates
  // --------------------------------------------------------------------------
  function setDataStatus(kind, text) {
    dom.dataStatus.dataset.state = kind;
    dom.dataStatusText.textContent = text;
  }

  function showAppState(title, desc, canRetry) {
    dom.appStateTitle.textContent = title;
    dom.appStateDesc.textContent = desc;
    dom.btnRetry.hidden = !canRetry;
    dom.appState.hidden = false;
  }

  function hideAppState() {
    dom.appState.hidden = true;
  }

  function setTimelineEnabled(enabled) {
    dom.timelineScrubber.disabled = !enabled;
    dom.btnTimelinePrev.disabled = !enabled;
    dom.btnTimelinePlay.disabled = !enabled;
    dom.btnTimelineNext.disabled = !enabled;
  }

  async function loadScan(stampIndex) {
    if (!state.scans.length) return;
    state.currentScanIndex = Math.max(0, Math.min(stampIndex, state.scans.length - 1));
    const scanItem = state.scans[state.currentScanIndex];
    state.currentStamp = scanItem.stamp;

    // Update Scrubber UI
    dom.timelineScrubber.value = state.currentScanIndex;
    dom.sliderStampDisplay.textContent = scanItem.display_time;
    if (scanItem.is_forecast) {
      dom.sliderStepDesc.textContent = `แบบจำลองคาดการณ์ล่วงหน้า +${scanItem.offset_min} นาที`;
      dom.sliderModeBadge.textContent = "พยากรณ์ล่วงหน้า";
      dom.sliderModeBadge.dataset.mode = "forecast";
    } else {
      dom.sliderStepDesc.textContent = "สแกนจริงจากดาวเทียม Himawari-9 AHI Band 13";
      dom.sliderModeBadge.textContent = "สแกนล่าสุด";
      dom.sliderModeBadge.dataset.mode = "observed";
    }

    try {
      const res = await fetch(`/api/scans/${scanItem.stamp}`);
      if (!res.ok) throw new Error(`Failed to load scan (${res.status})`);
      const data = await res.json();
      state.scanData = data;

      // Update top telemetry
      const tel = data.telemetry || {};
      const summary = data.summary || {};
      dom.telScanTime.textContent = `${data.thai_time} (${data.utc_time})`;
      dom.telLatency.textContent = tel.pipeline_latency_s != null ? `${tel.pipeline_latency_s}s` : "—";
      dom.telActiveCells.textContent = summary.total_objects != null ? summary.total_objects : "—";
      dom.telWarnings.textContent = summary.onset_warnings != null ? summary.onset_warnings : "—";
      hideAppState();
      setDataStatus("live", "ข้อมูลสด");

      renderMapLayers(data);

      // Keep an open point forecast in sync with the selected scan
      if (state.selectedPoint && dom.inspectorDrawer.classList.contains("open")) {
        fetchPointNowcast(state.selectedPoint.lat, state.selectedPoint.lon, { open: false });
      }
    } catch (err) {
      console.error("[ScanLoader] Error loading scan:", err);
      stopPlayback();
      setDataStatus("error", "โหลดรอบสแกนไม่สำเร็จ");
      showAppState("โหลดข้อมูลรอบนี้ไม่สำเร็จ", "ตรวจสอบว่าเซิร์ฟเวอร์และไฟล์ผลลัพธ์ยังอยู่ แล้วลองอีกครั้ง", true);
    }
  }

  // --------------------------------------------------------------------------
  // Timeline Animation & Player Controls
  // --------------------------------------------------------------------------
  function togglePlay() {
    if (!state.scans.length) return;
    if (state.isPlaying) {
      stopPlayback();
    } else {
      startPlayback();
    }
  }

  function startPlayback() {
    if (!state.scans.length) return;
    state.isPlaying = true;
    dom.btnTimelinePlay.setAttribute("aria-pressed", "true");
    dom.btnTimelinePlay.setAttribute("aria-label", "หยุดเล่นไทม์ไลน์");

    state.playIntervalId = setInterval(() => {
      let nextIdx = state.currentScanIndex + 1;
      if (nextIdx >= state.scans.length) {
        nextIdx = 0; // loop back
      }
      loadScan(nextIdx);
    }, state.playSpeedMs);
  }

  function stopPlayback() {
    state.isPlaying = false;
    dom.btnTimelinePlay.setAttribute("aria-pressed", "false");
    dom.btnTimelinePlay.setAttribute("aria-label", "เล่นไทม์ไลน์");
    if (state.playIntervalId) {
      clearInterval(state.playIntervalId);
      state.playIntervalId = null;
    }
  }

  // --------------------------------------------------------------------------
  // Pipeline Telemetry Modal
  // --------------------------------------------------------------------------
  let lastModalTrigger = null;

  async function openMissionControlModal() {
    if (!state.scans.length) return;
    const active = document.activeElement;
    lastModalTrigger = active && active !== document.body ? active : null;
    dom.missionControlModal.classList.remove("hidden");
    dom.missionControlModal.setAttribute("aria-hidden", "false");
    dom.btnCloseModal.focus();

    dom.modalTotalLatency.textContent = "กำลังโหลด…";
    dom.modalActiveTracks.textContent = "—";
    dom.modalOnsetWarnings.textContent = "—";
    dom.modalBoundaryStatus.textContent = "—";
    dom.modalBoundaryStatus.removeAttribute("data-tone");
    dom.stagesBarsContainer.innerHTML = "";
    dom.boundaryLogTerminal.innerHTML = "";

    try {
      const stampParam = state.currentStamp ? `?stamp=${state.currentStamp}` : "";
      const res = await fetch(`/api/telemetry${stampParam}`);
      if (!res.ok) throw new Error(`Telemetry fetch failed (${res.status})`);
      const tel = await res.json();

      dom.modalTotalLatency.textContent =
        tel.pipeline_latency_s != null ? `${tel.pipeline_latency_s} s (${tel.pipeline_latency_ms ?? "—"} ms)` : "—";
      dom.modalActiveTracks.textContent = tel.active_cells != null ? `${tel.active_cells} เซลล์` : "—";
      dom.modalOnsetWarnings.textContent = tel.onset_warnings != null ? `${tel.onset_warnings} จุด` : "—";
      const nearBoundary = Boolean(tel.boundary_flag);
      dom.modalBoundaryStatus.textContent = nearBoundary ? `มีเซลล์ใกล้ขอบเขต ${tel.boundary_count}` : "ปกติ (อยู่ในขอบเขต)";
      dom.modalBoundaryStatus.dataset.tone = nearBoundary ? "warn" : "ok";

      dom.stagesBarsContainer.innerHTML = "";
      (tel.stages || []).forEach((stg) => {
        const row = document.createElement("div");
        row.className = "stage-row";

        const meta = document.createElement("div");
        meta.className = "stage-meta";
        const name = document.createElement("span");
        name.className = "stage-name";
        name.textContent = `${stg.stage}: ${stg.name}`;
        const time = document.createElement("span");
        time.className = "stage-time";
        time.textContent = `${stg.ms} ms (${stg.pct}%)`;
        meta.append(name, time);

        const barBg = document.createElement("div");
        barBg.className = "stage-bar-bg";
        const barFill = document.createElement("div");
        barFill.className = "stage-bar-fill";
        barFill.style.width = `${Math.max(2, Math.min(100, stg.pct))}%`;
        barBg.appendChild(barFill);

        row.append(meta, barBg);
        dom.stagesBarsContainer.appendChild(row);
      });

      dom.boundaryLogTerminal.innerHTML = "";
      if (tel.boundary_logs && tel.boundary_logs.length) {
        tel.boundary_logs.forEach((log) => {
          const l = document.createElement("div");
          l.className = "log-line";
          l.dataset.tone = "warn";
          l.textContent = `[ขอบเขต] ${log}`;
          dom.boundaryLogTerminal.appendChild(l);
        });
      } else {
        const l = document.createElement("div");
        l.className = "log-line";
        l.dataset.tone = "ok";
        l.textContent = "ทุกเซลล์ที่ติดตามอยู่ในขอบเขตประมวลผลปกติ";
        dom.boundaryLogTerminal.appendChild(l);
      }
    } catch (err) {
      console.error("[Modal] Error:", err);
      dom.modalTotalLatency.textContent = "โหลดข้อมูลไม่สำเร็จ";
    }
  }

  function closeMissionControlModal() {
    dom.missionControlModal.classList.add("hidden");
    dom.missionControlModal.setAttribute("aria-hidden", "true");
    if (lastModalTrigger && lastModalTrigger.isConnected) lastModalTrigger.focus();
    lastModalTrigger = null;
  }

  // --------------------------------------------------------------------------
  // Event Listeners & Binding
  // --------------------------------------------------------------------------
  function setSearchMessage(text) {
    dom.searchMsg.textContent = text || "";
    dom.searchMsg.hidden = !text;
  }

  function parseCoords(raw) {
    const parts = raw.split(/[\s,]+/).filter(Boolean).map(Number);
    if (parts.length !== 2 || !Number.isFinite(parts[0]) || !Number.isFinite(parts[1])) return null;
    const [lat, lon] = parts;
    if (lat < -90 || lat > 90 || lon < -180 || lon > 180) return null;
    return { lat, lon };
  }

  function setupEventListeners() {
    dom.btnOpenTelemetry.addEventListener("click", openMissionControlModal);
    dom.btnCloseModal.addEventListener("click", closeMissionControlModal);
    dom.missionControlModal.addEventListener("click", (e) => {
      if (e.target === dom.missionControlModal) closeMissionControlModal();
    });

    document.addEventListener("keydown", (e) => {
      const modalOpen = !dom.missionControlModal.classList.contains("hidden");
      if (e.key === "Escape") {
        if (modalOpen) {
          closeMissionControlModal();
        } else if (dom.inspectorDrawer.classList.contains("open")) {
          closeInspector();
        }
        return;
      }
      // The modal only contains the close button, so keep Tab focus there.
      if (e.key === "Tab" && modalOpen) {
        e.preventDefault();
        dom.btnCloseModal.focus();
      }
    });

    dom.btnZoomIn.addEventListener("click", () => map.zoomIn());
    dom.btnZoomOut.addEventListener("click", () => map.zoomOut());

    dom.btnThemeToggle.addEventListener("click", () => {
      const next = initialTheme() === "light" ? "dark" : "light";
      try {
        localStorage.setItem("convrain-theme", next);
      } catch (e) {}
      applyTheme(next);
    });

    dom.searchForm.addEventListener("submit", (e) => {
      e.preventDefault();
      const point = parseCoords(dom.coordSearchInput.value);
      if (!point) {
        setSearchMessage("ป้อนพิกัดเป็น ละติจูด, ลองจิจูด เช่น 13.7563, 100.5018");
        return;
      }
      setSearchMessage("");
      map.setView([point.lat, point.lon], 9);
      lockTargetReticle(point.lat, point.lon);
    });

    dom.coordSearchInput.addEventListener("input", () => setSearchMessage(""));

    dom.btnMyGps.addEventListener("click", () => {
      if (!navigator.geolocation) {
        setSearchMessage("เบราว์เซอร์นี้ไม่รองรับการระบุตำแหน่ง");
        return;
      }
      setSearchMessage("");
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          const lat = parseFloat(pos.coords.latitude.toFixed(4));
          const lon = parseFloat(pos.coords.longitude.toFixed(4));
          map.setView([lat, lon], 10);
          lockTargetReticle(lat, lon);
        },
        () => setSearchMessage("ดึงตำแหน่งไม่สำเร็จ กรุณาอนุญาตให้เข้าถึงตำแหน่งแล้วลองอีกครั้ง")
      );
    });

    dom.presetChips.forEach((chip) => {
      chip.addEventListener("click", () => {
        const lat = parseFloat(chip.dataset.lat);
        const lon = parseFloat(chip.dataset.lon);
        map.setView([lat, lon], 9);
        lockTargetReticle(lat, lon);
      });
    });

    const layerBindings = [
      [dom.btnLayerFootprints, "footprints"],
      [dom.btnLayerParallax, "parallax"],
      [dom.btnLayerMotion, "motion"],
      [dom.btnFilterWarning, "warningOnly"],
      [dom.btnCompareParallax, "compareParallax"],
    ];
    layerBindings.forEach(([btn, key]) => {
      btn.addEventListener("click", () => {
        const next = !state.layers[key];
        state.layers[key] = next;
        if (key === "compareParallax") state.layers.rawSatellite = next;
        btn.setAttribute("aria-pressed", String(next));
        renderMapLayers(state.scanData);
      });
    });

    dom.btnCloseInspector.addEventListener("click", closeInspector);

    dom.btnExportCsv.addEventListener("click", () => {
      if (state.selectedTrackId) {
        window.open(`/api/objects/${state.selectedTrackId}/export`, "_blank");
      }
    });

    dom.timelineScrubber.addEventListener("input", (e) => {
      stopPlayback();
      loadScan(parseInt(e.target.value, 10));
    });

    dom.btnTimelinePlay.addEventListener("click", togglePlay);

    dom.btnTimelinePrev.addEventListener("click", () => {
      stopPlayback();
      loadScan(state.currentScanIndex - 1);
    });

    dom.btnTimelineNext.addEventListener("click", () => {
      stopPlayback();
      loadScan(state.currentScanIndex + 1);
    });

    dom.speedButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        dom.speedButtons.forEach((b) => {
          b.classList.remove("active");
          b.setAttribute("aria-pressed", "false");
        });
        btn.classList.add("active");
        btn.setAttribute("aria-pressed", "true");
        const spd = parseInt(btn.dataset.speed, 10);
        state.playSpeedMs = spd === 5 ? 400 : spd === 2 ? 900 : 1800;
        if (state.isPlaying) {
          stopPlayback();
          startPlayback();
        }
      });
    });

    dom.btnRetry.addEventListener("click", () => loadScans());
  }

  // --------------------------------------------------------------------------
  // Application Bootstrap & Scan State
  // --------------------------------------------------------------------------
  const timestampsKey = (scans) => scans.map((s) => s.stamp).join("|");
  let loadingScans = false;

  function latestObservedIndex(scans) {
    const firstForecast = scans.findIndex((s) => s.is_forecast);
    return firstForecast === -1 ? scans.length - 1 : Math.max(0, firstForecast - 1);
  }

  function clearLiveView() {
    stopPlayback();
    setTimelineEnabled(false);
    state.currentScanIndex = 0;
    state.scanData = null;
    state.currentStamp = null;
    state.selectedTrackId = null;
    state.selectedPoint = null;
    state.initialLockDone = false;
    renderMapLayers(null);
    layerReticle.clearLayers();
    closeInspector();
    dom.btnExportCsv.disabled = true;
    dom.btnOpenTelemetry.disabled = true;
    dom.telScanTime.textContent = "—";
    dom.telLatency.textContent = "—";
    dom.telActiveCells.textContent = "—";
    dom.telWarnings.textContent = "—";
    dom.lblNowMarker.textContent = "NOW —";
    dom.sliderStampDisplay.textContent = "—";
    dom.sliderStepDesc.textContent = "—";
    dom.sliderModeBadge.textContent = "—";
    dom.sliderModeBadge.removeAttribute("data-mode");
  }

  function applyScans(scans) {
    state.scans = scans;
    state.lastStampsKey = timestampsKey(scans);
    dom.timelineScrubber.max = Math.max(0, scans.length - 1);
    dom.lblNowMarker.textContent = `NOW ${scans[latestObservedIndex(scans)].thai_time}`;
    setTimelineEnabled(true);
    dom.btnOpenTelemetry.disabled = false;
    hideAppState();
    setDataStatus("live", "ข้อมูลสด");
  }

  function showEmptyState() {
    clearLiveView();
    setDataStatus("empty", "ไม่มีข้อมูล");
    showAppState(
      "ยังไม่มีข้อมูลสแกน",
      "ยังไม่พบไฟล์ผลลัพธ์ในโฟลเดอร์ที่เซิร์ฟเวอร์อ่านอยู่ (ค่าเริ่มต้น CONVRAIN_OUTPUT) รันไปป์ไลน์หรือระบุ --data-dir แล้วลองอีกครั้ง",
      true
    );
  }

  function startPolling() {
    if (state.pollId) return;
    state.pollId = setInterval(async () => {
      try {
        const res = await fetch("/api/scans");
        if (!res.ok) return;
        const data = await res.json();
        const scans = Array.isArray(data.scans) ? data.scans : [];
        const key = timestampsKey(scans);
        if (key === state.lastStampsKey) return;

        if (!scans.length) {
          state.scans = [];
          state.lastStampsKey = key;
          showEmptyState();
          return;
        }

        const wasAtLatest = state.currentScanIndex >= state.scans.length - 1;
        applyScans(scans);
        if (wasAtLatest) {
          await loadScan(latestObservedIndex(scans));
        }
        if (!state.initialLockDone) {
          state.initialLockDone = true;
          lockTargetReticle(13.7563, 100.5018, { focusInspector: false, openPanel: !isCompactLayout() });
        }
      } catch (e) {
        // keep the last good view; the next poll retries
      }
    }, 30000);
  }

  async function loadScans() {
    if (loadingScans) return;
    loadingScans = true;

    const isFirstLoad = !state.scans.length && !state.lastStampsKey;
    if (isFirstLoad) {
      setDataStatus("loading", "กำลังโหลด");
      showAppState("กำลังโหลดข้อมูลสแกน", "ระบบกำลังอ่านรายการรอบสแกนจากเซิร์ฟเวอร์", false);
    }

    try {
      const res = await fetch("/api/scans");
      if (!res.ok) throw new Error(`Scan list failed (${res.status})`);
      const data = await res.json();
      const scans = Array.isArray(data.scans) ? data.scans : [];
      const key = timestampsKey(scans);

      if (!scans.length) {
        state.scans = [];
        state.lastStampsKey = key;
        showEmptyState();
        startPolling();
        return;
      }

      if (key === state.lastStampsKey) {
        if (!state.scanData) {
          await loadScan(state.currentScanIndex);
        } else {
          hideAppState();
          setDataStatus("live", "ข้อมูลสด");
        }
        startPolling();
        return;
      }

      const hadScans = state.scans.length > 0;
      const wasAtLatest = state.currentScanIndex >= state.scans.length - 1;
      applyScans(scans);

      if (!hadScans) {
        await loadScan(latestObservedIndex(scans));
        if (!state.initialLockDone) {
          state.initialLockDone = true;
          lockTargetReticle(13.7563, 100.5018, { focusInspector: false, openPanel: !isCompactLayout() });
        }
      } else if (wasAtLatest) {
        await loadScan(latestObservedIndex(scans));
      }

      startPolling();
    } catch (err) {
      console.error("[Init] Error:", err);
      setDataStatus("error", "เชื่อมต่อไม่ได้");
      showAppState(
        "โหลดข้อมูลไม่สำเร็จ",
        "เชื่อมต่อเซิร์ฟเวอร์ไม่ได้ ตรวจสอบว่าเว็บเซิร์ฟเวอร์ยังทำงานอยู่แล้วลองอีกครั้ง",
        true
      );
    } finally {
      loadingScans = false;
    }
  }

  async function init() {
    applyTheme(initialTheme());
    initMap();
    setupEventListeners();
    setTimelineEnabled(false);
    await loadScans();
  }

  // Run on DOM ready
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
