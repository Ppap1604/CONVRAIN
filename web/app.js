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
      satellite: true,
      motion: true,
      impacts: true,
      graticule: true,
      parallax: true,
      smooth: true,
      warningOnly: false,
    },
    satelliteOpacity: 0.35,
    datasets: [],
    currentDataset: null,
    selectedHistory: [],
    mapMode: "2d",
    mapConfigReady: false,
    fitPending: true,
    savedView: null,
    savedLegendCollapsed: false,
    globe: { world: null, loading: null, lastPolygonClick: 0 },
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
    globeView: document.getElementById("globe"),
    btnMap3d: document.getElementById("btn-map-3d"),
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
    btnDatasetSwitch: document.getElementById("btn-dataset-switch"),
    datasetName: document.getElementById("dataset-name"),
    btnLayerFootprints: document.getElementById("btn-layer-footprints"),
    btnLayerSatellite: document.getElementById("btn-layer-satellite"),
    btnLayerParallax: document.getElementById("btn-layer-parallax"),
    btnLayerMotion: document.getElementById("btn-layer-motion"),
    btnLayerImpacts: document.getElementById("btn-layer-impacts"),
    btnLayerGraticule: document.getElementById("btn-layer-graticule"),
    btnToggleSmooth: document.getElementById("btn-toggle-smooth"),
    btnFilterWarning: document.getElementById("btn-filter-warning"),
    opacityRow: document.getElementById("opacity-row"),
    sliderCloudOpacity: document.getElementById("slider-cloud-opacity"),
    lblCloudOpacity: document.getElementById("lbl-cloud-opacity"),
    legendCard: document.querySelector(".legend-card"),
    btnToggleLegend: document.getElementById("btn-toggle-legend"),
    legendBody: document.getElementById("legend-body"),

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
    inspSummary: document.getElementById("insp-summary"),
    inspTrackId: document.getElementById("insp-track-id"),
    inspParallaxTag: document.getElementById("insp-parallax-tag"),
    inspShiftDesc: document.getElementById("insp-shift-desc"),
    inspTbMin: document.getElementById("insp-tb-min"),
    inspTbC: document.getElementById("insp-tb-c"),
    inspCoolingRate: document.getElementById("insp-cooling-rate"),
    inspRainRate: document.getElementById("insp-rain-rate"),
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
    lblZoneStart: document.getElementById("lbl-zone-start"),
    lblZoneEnd: document.getElementById("lbl-zone-end"),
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
    stageSection: document.getElementById("stage-section"),
    logSection: document.getElementById("log-section"),
  };

  // --------------------------------------------------------------------------
  // Map Engine (Leaflet with Deep Obsidian Tiles)
  // --------------------------------------------------------------------------
  let map;
  let layerFootprints = L.layerGroup();
  let layerRawFootprints = L.layerGroup();
  let layerParallaxVectors = L.layerGroup();
  let layerMotionVectors = L.layerGroup();
  let layerImpactZones = L.layerGroup();
  let layerGraticule = L.layerGroup();
  let layerReticle = L.layerGroup();
  let satelliteOverlay = null;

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

  // Map configuration persists across reloads (layers, opacity, mode, view).
  const MAP_CONFIG_KEY = "convrain-map-config";

  function loadMapConfig() {
    try {
      const cfg = JSON.parse(localStorage.getItem(MAP_CONFIG_KEY) || "null");
      if (!cfg) return;
      if (cfg.layers) Object.assign(state.layers, cfg.layers);
      if (typeof cfg.satelliteOpacity === "number") state.satelliteOpacity = cfg.satelliteOpacity;
      if (cfg.mapMode === "3d") state.mapMode = "3d";
      if (cfg.view && Number.isFinite(cfg.view.lat) && Number.isFinite(cfg.view.lon) && Number.isFinite(cfg.view.zoom)) {
        state.savedView = cfg.view;
      }
      state.savedLegendCollapsed = !!cfg.legendCollapsed;
    } catch (e) {
      // Ignore a corrupt or unavailable store.
    }
  }

  function saveMapConfig() {
    if (!state.mapConfigReady) return;
    try {
      localStorage.setItem(MAP_CONFIG_KEY, JSON.stringify({
        layers: state.layers,
        satelliteOpacity: state.satelliteOpacity,
        mapMode: state.mapMode,
        legendCollapsed: dom.legendCard.classList.contains("collapsed"),
        view: map
          ? { lat: map.getCenter().lat, lon: map.getCenter().lng, zoom: map.getZoom() }
          : state.savedView,
      }));
    } catch (e) {
      // Private mode / quota: configuration just won't persist.
    }
  }

  function applyStoredControls() {
    [
      [dom.btnLayerFootprints, "footprints"],
      [dom.btnLayerSatellite, "satellite"],
      [dom.btnLayerParallax, "parallax"],
      [dom.btnLayerMotion, "motion"],
      [dom.btnLayerImpacts, "impacts"],
      [dom.btnLayerGraticule, "graticule"],
      [dom.btnToggleSmooth, "smooth"],
      [dom.btnFilterWarning, "warningOnly"],
    ].forEach(([btn, key]) => btn.setAttribute("aria-pressed", String(state.layers[key])));

    const pct = Math.round(state.satelliteOpacity * 100);
    dom.sliderCloudOpacity.value = String(pct);
    dom.lblCloudOpacity.textContent = `${pct}%`;
    dom.opacityRow.hidden = !state.layers.satellite;

    if (state.savedLegendCollapsed) {
      dom.legendCard.classList.add("collapsed");
      dom.btnToggleLegend.setAttribute("aria-expanded", "false");
    }
    state.mapConfigReady = true;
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
    renderGraticule();
    if (state.scanData) renderSatelliteClouds(state.scanData);
    applyGlobeTheme();
  }

  // --------------------------------------------------------------------------
  // Time helpers (API gives ISO UTC only)
  // --------------------------------------------------------------------------
  const THAI_OFFSET_MS = 7 * 60 * 60 * 1000;

  function parseStamp(stamp) {
    const m = /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})Z$/.exec(stamp || "");
    return m ? new Date(Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5])) : null;
  }

  function scanDate(item) {
    if (item && item.scan_time) {
      const d = new Date(item.scan_time);
      if (!Number.isNaN(d.getTime())) return d;
    }
    return parseStamp(item && item.stamp);
  }

  function clockText(d, offsetMs) {
    const t = new Date(d.getTime() + offsetMs);
    return `${String(t.getUTCHours()).padStart(2, "0")}:${String(t.getUTCMinutes()).padStart(2, "0")}`;
  }

  function thaiClock(d) { return d ? `${clockText(d, THAI_OFFSET_MS)} น.` : "—"; }
  function thaiDateClock(d) {
    if (!d) return "—";
    const t = new Date(d.getTime() + THAI_OFFSET_MS);
    return `${String(t.getUTCDate()).padStart(2, "0")}/${String(t.getUTCMonth() + 1).padStart(2, "0")} ${thaiClock(d)}`;
  }
  function utcClock(d) { return d ? `${clockText(d, 0)} UTC` : "—"; }
  function displayClock(d) { return d ? `${thaiDateClock(d)} (${utcClock(d)})` : "—"; }

  function initMap() {
    const view = state.savedView;
    map = L.map("map", {
      center: view ? [view.lat, view.lon] : [14.5, 101.0],
      zoom: view ? view.zoom : 7,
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

    // Satellite cloud shadows sit under weather vectors; graticule under both.
    map.createPane("satellitePane");
    map.getPane("satellitePane").style.zIndex = "350";
    map.getPane("satellitePane").style.pointerEvents = "none";

    map.createPane("graticulePane");
    map.getPane("graticulePane").style.zIndex = "380";
    map.getPane("graticulePane").style.pointerEvents = "none";

    setBaseMap(initialTheme());

    // Add layer groups to map
    layerRawFootprints.addTo(map);
    layerParallaxVectors.addTo(map);
    layerGraticule.addTo(map);
    layerFootprints.addTo(map);
    layerMotionVectors.addTo(map);
    layerImpactZones.addTo(map);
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

    map.on("moveend", () => {
      renderGraticule();
      saveMapConfig();
    });
    map.on("zoomend", () => { if (state.scanData) renderMapLayers(state.scanData); });
    renderGraticule();
  }

  // --------------------------------------------------------------------------
  // 3D globe view (globe.gl is loaded on demand)
  // --------------------------------------------------------------------------
  function ensureGlobeLoaded() {
    if (window.Globe) return Promise.resolve();
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = "/static/vendor/globe.gl.min.js";
      s.async = true;
      s.onload = () => resolve();
      s.onerror = () => reject(new Error("globe.gl failed to load"));
      document.head.appendChild(s);
    });
  }

  function globePolygonColor(minBt, warn) {
    if (warn) return "rgba(222, 122, 94, 0.82)";
    if (minBt < 210) return "rgba(141, 78, 91, 0.82)";
    if (minBt < 230) return "rgba(107, 91, 117, 0.82)";
    return "rgba(201, 142, 75, 0.78)";
  }

  const GLOBE_TILE_BASES = {
    dark: "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile",
    light: "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile",
  };

  function globeTileUrl(x, y, l) {
    const base = initialTheme() === "light" ? GLOBE_TILE_BASES.light : GLOBE_TILE_BASES.dark;
    return `${base}/${l}/${y}/${x}`;
  }

  async function ensureGlobe() {
    if (state.globe.world) return state.globe.world;
    if (state.globe.loading) return state.globe.loading;

    state.globe.loading = (async () => {
      await ensureGlobeLoaded();
      const el = dom.globeView;
      const world = Globe()(el)
        .backgroundColor("rgba(0,0,0,0)")
        .showGraticules(true)
        .showAtmosphere(true)
        .atmosphereAltitude(0.12)
        .globeTileEngineUrl((x, y, l) => globeTileUrl(x, y, l))
        .polygonAltitude(0.012)
        .polygonCapCurvatureResolution(2)
        .polygonsTransitionDuration(0)
        .polygonCapColor((d) => d.capColor)
        .polygonSideColor((d) => d.sideColor)
        .polygonStrokeColor((d) => d.strokeColor)
        .polygonLabel((d) => d.label)
        .onPolygonHover((poly) => { el.style.cursor = poly ? "pointer" : "grab"; })
        .onPolygonClick((d) => {
          state.globe.lastPolygonClick = Date.now();
          if (d.kind === "impact" && d.center) lockTargetReticle(d.center[1], d.center[0]);
          else if (d.lat != null) lockTargetReticle(d.lat, d.lon);
        })
        .onGlobeClick(({ lat, lng }) => {
          if (Date.now() - state.globe.lastPolygonClick < 300) return;
          lockTargetReticle(parseFloat(lat.toFixed(4)), parseFloat(lng.toFixed(4)));
        })
        .pathsData([])
        .pathPoints((d) => d.points)
        .pathPointLat((p) => p[1])
        .pathPointLng((p) => p[0])
        .pathColor((d) => d.color)
        .pathStroke(1.4)
        .pathTransitionDuration(0)
        .htmlElementsData([])
        .htmlLat((d) => d.lat)
        .htmlLng((d) => d.lng)
        .htmlAltitude(0.012)
        .htmlTransitionDuration(0)
        .htmlElement((d) => buildGlobeReticle(d.lat, d.lng))
        .htmlElementVisibilityModifier((el, visible) => {
          el.style.opacity = visible ? "1" : "0";
          el.style.pointerEvents = visible ? "auto" : "none";
        });

      const objects = (state.scanData && state.scanData.doc && state.scanData.doc.objects) || [];
      const pts = objects.filter((o) => o.geometry).map((o) => o.geometry.coordinates);
      const center = pts.length
        ? { lat: pts.reduce((s, p) => s + p[1], 0) / pts.length, lng: pts.reduce((s, p) => s + p[0], 0) / pts.length }
        : { lat: 14.5, lng: 101 };
      world.pointOfView({ ...center, altitude: 1.1 });
      state.globe.world = world;
      applyGlobeTheme();
      renderGlobeLayers(state.scanData);
      return world;
    })();

    try {
      return await state.globe.loading;
    } finally {
      state.globe.loading = null;
    }
  }

  // Same reticle language as the 2D map, but as an interactive HTML overlay.
  function buildGlobeReticle(lat, lon) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "globe-reticle-btn";
    btn.title = "เปิดพยากรณ์เฉพาะจุด";
    btn.setAttribute("aria-label", `จุดล็อกเป้า ${lat}, ${lon} เปิดพยากรณ์เฉพาะจุด`);
    btn.innerHTML = `
      <div class="spacex-reticle-container">
        <div class="reticle-outer-ring"></div>
        <div class="reticle-inner-ring"></div>
        <div class="reticle-crosshair-h"></div>
        <div class="reticle-crosshair-v"></div>
        <div class="reticle-center-dot"></div>
        <div class="reticle-risk-label">LOCK [${lat}, ${lon}]</div>
      </div>`;
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      fetchPointNowcast(lat, lon, { open: true, focus: true });
    });
    return btn;
  }

  function applyGlobeTheme() {    const world = state.globe.world;
    if (!world) return;
    const light = initialTheme() === "light";
    const mat = world.globeMaterial();
    // The sphere shows through while tiles load; tiles themselves are separate meshes.
    if (mat && mat.color) mat.color.set(light ? "#E1D9CB" : "#171817");
    if (mat && mat.emissive) mat.emissive.set(light ? "#000000" : "#090A09");
    world.atmosphereColor(light ? "#8A5E2E" : "#C9A87C");
    // Re-arm the tile engine so dark/light tiles swap with the theme.
    // shortcut: reloading is async, so the globe looks empty for a few seconds
    // after a theme switch; the sphere color above covers that gap.
    world.globeTileEngineUrl((x, y, l) => globeTileUrl(x, y, l));
    world.globeTileEngineClearCache();
    if (mat) mat.needsUpdate = true;
  }

  function renderGlobeLayers(data) {
    const world = state.globe.world;
    if (!world) return;
    if (!data) {
      world.polygonsData([]).pathsData([]).htmlElementsData([]);
      dom.globeView.dataset.polygons = "0";
      return;
    }

    const byId = objectMap(data);
    const polys = [];
    const maxCells = 80;

    ((data.footprints && data.footprints.features) || []).slice(0, maxCells).forEach((feat) => {
      const oid = feat.id || (feat.properties && feat.properties.object_id);
      const obj = byId.get(oid);
      if (!obj) return;
      const warn = isWarningObject(obj);
      if (state.layers.warningOnly && !warn) return;
      const minBt = (obj.cloud_top && obj.cloud_top.min_bt_10p4) ?? 300;
      const [lon, lat] = obj.geometry ? obj.geometry.coordinates : [0, 0];
      const p30 = Math.round(((obj.onset && obj.onset.p_within_30min) || 0) * 100);
      polys.push({
        kind: "footprint",
        objectId: oid,
        lat,
        lon,
        geometry: state.layers.smooth ? smoothGeometry(feat.geometry, 2) : feat.geometry,
        capColor: globePolygonColor(minBt, warn),
        sideColor: "rgba(0,0,0,0.2)",
        strokeColor: warn ? "#F0A48E" : "#8EAEBA",
        label: `<div class="tooltip-title">${oid}</div>
          <div class="tooltip-row"><span>อุณหภูมิยอดเมฆต่ำสุด</span> <strong>${minBt.toFixed(1)} K</strong></div>
          <div class="tooltip-row"><span>โอกาสเกิดฝน 30 น.</span> <strong>${p30}%</strong></div>`,
      });
    });

    if (state.layers.impacts && data.impact_zones && data.impact_zones.features) {
      data.impact_zones.features.slice(0, maxCells).forEach((feat) => {
        const pr = feat.properties || {};
        if (state.layers.warningOnly && (pr.p_within_30min || 0) < 0.5 && !(pr.rain_rate_mm_hr > 0)) return;
        polys.push({
          kind: "impact",
          geometry: feat.geometry,
          center: pr.target_center,
          capColor: "rgba(222, 122, 94, 0.28)",
          sideColor: "rgba(0,0,0,0)",
          strokeColor: "rgba(222, 122, 94, 0.9)",
          label: `<div class="tooltip-title">พื้นที่คาดฝนตก</div>
            <div class="tooltip-row"><span>คาดถึง</span> <strong>${pr.eta_th || "—"}</strong></div>
            <div class="tooltip-row"><span>โอกาสฝน 30 น.</span> <strong>${pr.p_within_30min == null ? "—" : Math.round(pr.p_within_30min * 100) + "%"}</strong></div>`,
        });
      });
    }

    world.polygonsData(polys);
    world.pathsData(state.layers.motion
      ? (data.trajectories || []).slice(0, maxCells).map((t) => ({ points: t.path, color: "rgba(201,168,124,0.9)" }))
      : []);
    world.htmlElementsData(state.selectedPoint ? [{ lat: state.selectedPoint.lat, lng: state.selectedPoint.lon }] : []);
    dom.globeView.dataset.polygons = String(polys.length);
  }

  async function setMapMode(mode) {
    const is3d = mode === "3d";
    state.mapMode = is3d ? "3d" : "2d";
    dom.btnMap3d.setAttribute("aria-pressed", String(is3d));
    dom.btnMap3d.setAttribute("aria-label", is3d ? "สลับเป็นแผนที่ 2 มิติ" : "สลับเป็นแผนที่ 3 มิติ");
    dom.mapContainer.hidden = is3d;
    dom.globeView.hidden = !is3d;

    if (is3d) {
      try {
        await ensureGlobe();
        state.globe.world.resumeAnimation();
        const el = dom.globeView;
        state.globe.world.width(el.clientWidth).height(el.clientHeight);
        renderGlobeLayers(state.scanData);
      } catch (err) {
        console.error("[Globe] Error:", err);
        dom.globeView.hidden = true;
        dom.mapContainer.hidden = false;
        state.mapMode = "2d";
        dom.btnMap3d.setAttribute("aria-pressed", "false");
      }
    } else if (map) {
      // The globe stays initialized; pause its render loop while hidden.
      if (state.globe.world) state.globe.world.pauseAnimation();
      map.invalidateSize();
    }
    saveMapConfig();
  }

  // --------------------------------------------------------------------------
  // SpaceX Target Reticle & Concentric Risk Rings
  // --------------------------------------------------------------------------
  function lockTargetReticle(lat, lon, { focusInspector = true, openPanel = true } = {}) {
    state.selectedPoint = { lat, lon };
    if (state.globe.world) state.globe.world.htmlElementsData([{ lat, lng: lon }]);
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
    state.selectedHistory = [];
    dom.inspParallaxTag.hidden = true;
    dom.btnExportCsv.disabled = true;
    [
      dom.inspConfBadge, dom.inspEtaSub, dom.inspSummary, dom.inspTrackId, dom.inspShiftDesc,
      dom.inspTbMin, dom.inspTbC, dom.inspCoolingRate, dom.inspRainRate,
      dom.inspAreaTotal, dom.inspVelocity, dom.inspDirection, dom.inspDirDeg,
    ].forEach((el) => { el.textContent = "—"; });
    dom.inspTrackId.textContent = "Track ID: —";
    dom.inspStatusBadge.className = "status-pill";
    dom.inspStatusBadge.textContent = "—";
    dom.inspHeadline.textContent = "—";
    dom.inspConfBar.style.width = "0%";
    dom.inspCoolingRate.dataset.tone = "";
    dom.microChartSvg.innerHTML = "";
    dom.chartTimeStart.textContent = "—";
    dom.chartTimeEnd.textContent = "—";
  }

  let pointRequestId = 0;

  async function fetchPointNowcast(lat, lon, { open = true, focus = false } = {}) {
    const requestId = ++pointRequestId;
    try {
      const stampParam = state.currentStamp ? `&stamp=${state.currentStamp}` : "";
      const res = await fetch(`/api/nowcast/point?lat=${lat}&lon=${lon}${stampParam}`);
      if (!res.ok) throw new Error(`Point nowcast failed (${res.status})`);
      const data = await res.json();
      if (requestId !== pointRequestId) return; // a newer lock won
      dom.inspError.hidden = true;
      renderInspector(data);
      if (open) openInspector(focus);
    } catch (err) {
      if (requestId !== pointRequestId) return;
      console.error("[Nowcast] Error:", err);
      clearInspectorData();
      dom.inspError.textContent = "พยากรณ์จุดนี้ไม่สำเร็จ ตรวจการเชื่อมต่อแล้วลองล็อกจุดอีกครั้ง";
      dom.inspError.hidden = false;
      if (open) openInspector(focus);
    }
  }

  const ALERT_STYLES = {
    danger: { cls: "status-warning", bar: "warn", text: "เตือนฝน" },
    warning: { cls: "status-watch", bar: "watch", text: "เฝ้าระวัง" },
    notice: { cls: "status-watch", bar: "watch", text: "เฝ้าระวัง" },
    safe: { cls: "status-clear", bar: "clear", text: "ปลอดภัย" },
  };

  function formatKmh(speedMs) {
    return speedMs == null ? "—" : `${(speedMs * 3.6).toFixed(0)} กม./ชม.`;
  }

  function renderInspector(data) {
    const alert = ALERT_STYLES[data.alert_level] || ALERT_STYLES.safe;
    dom.inspStatusBadge.className = "status-pill";
    dom.inspStatusBadge.classList.add(alert.cls);
    dom.inspStatusBadge.textContent = data.status_label || alert.text;
    dom.inspConfBar.dataset.state = alert.bar;

    const metrics = data.metrics || {};
    const p30 = metrics.p_within_30min;
    const pct = p30 == null ? 0 : Math.max(0, Math.min(100, Math.round(p30 * 100)));
    dom.inspHeadline.textContent = data.status_label || "ตรวจวัดสภาพอากาศสำเร็จ";
    dom.inspConfBadge.textContent = p30 == null ? "โอกาสฝน 30 น. —" : `โอกาสฝน 30 น. ${pct}%`;
    dom.inspConfBar.style.width = `${pct}%`;

    const subParts = [];
    if (metrics.eta_median_th) subParts.push(`เวลาท้องถิ่น ${metrics.eta_median_th}`);
    if (Array.isArray(metrics.eta_window_th) && metrics.eta_window_th.length === 2) {
      subParts.push(`ช่วง ${metrics.eta_window_th[0]} – ${metrics.eta_window_th[1]}`);
    }
    if (metrics.rain_rate_mm_hr != null) subParts.push(`ฝน ${metrics.rain_rate_mm_hr} มม./ชม.`);
    if (metrics.distance_km != null) subParts.push(`ห่าง ${metrics.distance_km} กม.`);
    dom.inspEtaSub.textContent = subParts.join(" | ") || `รอบสแกน ${data.scan_time_th || "—"}`;
    dom.inspSummary.textContent = data.summary_th || "—";

    const obj = data.target_object;
    if (obj) {
      state.selectedTrackId = obj.object_id;
      dom.inspParallaxTag.hidden = !(obj.geometry_parallax_corrected && obj.parallax_shift_km);
      dom.inspTrackId.textContent = `Track ID: ${obj.object_id}`;
      dom.inspShiftDesc.textContent = "ปรับแก้พิกัดตกกระทบพื้นดิน: ";
      const shiftStrong = document.createElement("strong");
      shiftStrong.textContent = `${obj.parallax_shift_km ?? "—"} กม.`;
      dom.inspShiftDesc.append(shiftStrong, " (True Ground Footprint)");

      const bt = obj.cloud_top ? obj.cloud_top.min_bt_10p4 : null;
      const cooling = obj.cloud_top ? obj.cloud_top.cooling_rate_10min_K : null;
      const motion = obj.motion || {};
      dom.inspTbMin.textContent = bt == null ? "—" : `${bt} K`;
      dom.inspTbC.textContent = bt == null ? "—" : `(${(bt - 273.15).toFixed(1)} °C)`;
      dom.inspCoolingRate.textContent = cooling == null ? "—" : `${cooling} K/min`;
      dom.inspCoolingRate.dataset.tone = cooling != null && cooling < 0 ? "warn" : "";
      dom.inspRainRate.textContent = metrics.rain_rate_mm_hr == null ? "—" : `${metrics.rain_rate_mm_hr} มม./ชม.`;
      dom.inspAreaTotal.textContent = obj.area_km2 == null ? "—" : `${obj.area_km2} km²`;
      dom.inspVelocity.textContent = formatKmh(motion.speed_ms);
      dom.inspDirection.textContent = motion.direction_deg == null ? "—" : compassThai(motion.direction_deg);
      dom.inspDirDeg.textContent = motion.direction_deg == null ? "—" : `${motion.direction_deg}° (${compassThai(motion.direction_deg)})`;
    } else {
      state.selectedTrackId = null;
      dom.inspParallaxTag.hidden = true;
      dom.inspTrackId.textContent = "Track ID: —";
      dom.inspShiftDesc.textContent = "ไม่พบกลุ่มเมฆพาความร้อนในรัศมีเฝ้าระวัง";
      dom.inspTbMin.textContent = "—";
      dom.inspTbC.textContent = "—";
      dom.inspCoolingRate.textContent = "—";
      dom.inspCoolingRate.dataset.tone = "";
      dom.inspRainRate.textContent = "—";
      dom.inspAreaTotal.textContent = "—";
      dom.inspVelocity.textContent = "—";
      dom.inspDirection.textContent = "—";
      dom.inspDirDeg.textContent = "—";
    }

    state.selectedHistory = [];
    dom.btnExportCsv.disabled = true;
    renderMicroTimeseries([]);
    if (state.selectedTrackId) loadTrackHistory(state.selectedTrackId);
  }

  async function loadTrackHistory(objectId) {
    try {
      const res = await fetch(`/api/objects/${encodeURIComponent(objectId)}/history`);
      if (!res.ok) throw new Error(`History failed (${res.status})`);
      const data = await res.json();
      if (state.selectedTrackId !== objectId) return; // a newer lock won
      state.selectedHistory = Array.isArray(data.history) ? data.history : [];
      const days = state.selectedHistory.map((h) => (h.stamp || "").slice(0, 8)).filter(Boolean);
      const multiDay = days.length > 1 && days[0] !== days[days.length - 1];
      const fmtStamp = (stamp) => {
        if (!stamp) return "—";
        const hm = `${stamp.slice(9, 11)}:${stamp.slice(11, 13)}`;
        return multiDay ? `${stamp.slice(6, 8)}/${stamp.slice(4, 6)} ${hm}` : hm;
      };
      const points = state.selectedHistory
        .filter((h) => h.min_bt != null)
        .map((h) => ({
          time_short: fmtStamp(h.stamp),
          min_bt: h.min_bt,
          onset_prob: h.p30 == null ? 0 : h.p30 * 100,
        }));
      renderMicroTimeseries(points);
      dom.btnExportCsv.disabled = state.selectedHistory.length === 0;
    } catch (err) {
      console.error("[History] Error:", err);
      if (state.selectedTrackId !== objectId) return;
      renderMicroTimeseries([]);
      dom.btnExportCsv.disabled = true;
    }
  }

  function exportTrackCsv() {
    if (!state.selectedHistory.length) return;
    const cols = ["stamp", "scan_time", "status", "min_bt", "cooling_rate", "rain_rate", "p30", "p60"];
    const lines = [cols.join(",")];
    state.selectedHistory.forEach((row) => {
      lines.push(cols.map((c) => {
        const text = row[c] == null ? "" : String(row[c]);
        return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
      }).join(","));
    });
    const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `convrain_${state.selectedTrackId || "track"}.csv`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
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
  // Map Layer Rendering: Satellite deck, footprints, trajectories, impacts
  // --------------------------------------------------------------------------
  function objectMap(data) {
    const byId = new Map();
    ((data && data.doc && data.doc.objects) || []).forEach((o) => byId.set(o.object_id, o));
    return byId;
  }

  function isWarningObject(obj) {
    const p30 = (obj.onset && obj.onset.p_within_30min) || 0;
    return p30 >= 0.5 || obj.status === "raining" || obj.status === "peak";
  }

  function compassThai(deg) {
    const dirs = ["เหนือ", "ตะวันออกเฉียงเหนือ", "ตะวันออก", "ตะวันออกเฉียงใต้", "ใต้", "ตะวันตกเฉียงใต้", "ตะวันตก", "ตะวันตกเฉียงเหนือ"];
    return dirs[Math.round((((deg % 360) + 360) % 360) / 45) % 8];
  }

  function extendBoundsWithGeometry(bounds, geom) {
    if (!geom || !geom.coordinates) return;
    const walk = (coords) => {
      if (typeof coords[0] === "number") bounds.extend([coords[1], coords[0]]);
      else coords.forEach(walk);
    };
    walk(geom.coordinates);
  }

  // Keep the scan visible when the next dataset sits outside the current view.
  function revealScanBounds(data, force = false) {
    const bounds = L.latLngBounds([]);
    ((data && data.footprints && data.footprints.features) || []).forEach((f) => extendBoundsWithGeometry(bounds, f.geometry));
    if (!bounds.isValid()) return;
    if (force || !map.getBounds().contains(bounds)) {
      map.fitBounds(bounds.pad(0.15), { maxZoom: 9 });
    }
  }

  function renderMapLayers(data) {    layerFootprints.clearLayers();
    layerRawFootprints.clearLayers();
    layerParallaxVectors.clearLayers();
    layerMotionVectors.clearLayers();
    layerImpactZones.clearLayers();

    renderSatelliteClouds(data);
    if (state.globe.world && state.mapMode === "3d") renderGlobeLayers(data);

    if (!data) return;

    const byId = objectMap(data);
    const objects = [...byId.values()];

    // Level of detail: keep the busiest cells when a real scan has many objects.
    const zoom = map ? map.getZoom() : 7;
    const maxCells = zoom >= 9 ? 160 : zoom >= 8 ? 65 : 30;
    const cellRank = (obj) => (isWarningObject(obj) ? 1000 : 0) + ((obj.onset && obj.onset.p_within_30min) || 0) * 100;
    let footprintFeatures = (data.footprints && data.footprints.features) || [];
    if (footprintFeatures.length > maxCells) {
      footprintFeatures = [...footprintFeatures].sort((a, b) => {
        const oa = byId.get(a.id || (a.properties && a.properties.object_id)) || {};
        const ob = byId.get(b.id || (b.properties && b.properties.object_id)) || {};
        return cellRank(ob) - cellRank(oa);
      }).slice(0, maxCells);
    }

    // 1. Ground footprints, joined with their object record
    if (state.layers.footprints && footprintFeatures.length) {
      footprintFeatures.forEach((feat) => {
        const oid = feat.id || (feat.properties && feat.properties.object_id);
        const obj = byId.get(oid);
        if (!obj) return;
        const warn = isWarningObject(obj);
        if (state.layers.warningOnly && !warn) return;

        const minBt = (obj.cloud_top && obj.cloud_top.min_bt_10p4) ?? 300;
        let fillColor = "#4A6B82";
        let strokeColor = "#7E9AA8";
        let fillOpacity = 0.5;
        if (warn) {
          fillColor = "#DE7A5E";
          strokeColor = "#F0A48E";
          fillOpacity = 0.62;
        } else if (minBt < 210) {
          fillColor = "#8D4E5B";
          strokeColor = "#D99B52";
        } else if (minBt < 230) {
          fillColor = "#6B5B75";
          strokeColor = "#8EAEBA";
        } else if (obj.status === "developing") {
          fillColor = "#C98E4B";
          strokeColor = "#D99B52";
        }

        const geometry = state.layers.smooth ? smoothGeometry(feat.geometry, 2) : feat.geometry;
        const [pcLon, pcLat] = obj.geometry ? obj.geometry.coordinates : [0, 0];
        const p30 = ((obj.onset && obj.onset.p_within_30min) || 0) * 100;
        const cooling = obj.cloud_top ? obj.cloud_top.cooling_rate_10min_K : null;
        const minBtC = (minBt - 273.15).toFixed(1);
        const shift = obj.parallax_shift_km;

        const geo = L.geoJSON({ ...feat, geometry }, {
          style: {
            color: strokeColor,
            weight: warn ? 2 : 1.2,
            fillColor,
            fillOpacity,
            className: warn ? "footprint-warn" : "footprint",
          },
        });

        geo.on("click", (e) => {
          L.DomEvent.stopPropagation(e);
          lockTargetReticle(pcLat, pcLon);
        });

        geo.bindTooltip(
          `<div class="tooltip-title">${oid}</div>
           <div class="tooltip-row"><span>อุณหภูมิยอดเมฆต่ำสุด</span> <strong>${minBt.toFixed(1)} K (${minBtC} °C)</strong></div>
           <div class="tooltip-row"><span>อัตราเย็นลง</span> <strong>${cooling == null ? "—" : cooling + " K/min"}</strong></div>
           <div class="tooltip-row"><span>แก้ Parallax</span> <strong>${shift == null ? "—" : shift + " กม."}</strong></div>
           <div class="tooltip-row"><span>โอกาสเกิดฝน 30 น.</span> <strong>${Math.round(p30)}%</strong></div>`,
          { sticky: true, className: "hud-tooltip" }
        );

        geo.addTo(layerFootprints);
      });
    }

    // 2. Parallax vectors: raw satellite position -> corrected ground position
    if (state.layers.parallax) {
      objects.forEach((obj) => {
        if (!obj.geometry || obj.lat_raw == null || obj.lon_raw == null) return;
        const [pcLon, pcLat] = obj.geometry.coordinates;
        const raw = [obj.lat_raw, obj.lon_raw];
        if (Math.abs(raw[0] - pcLat) < 1e-4 && Math.abs(raw[1] - pcLon) < 1e-4) return;
        L.polyline([raw, [pcLat, pcLon]], {
          color: "rgba(142, 174, 186, 0.75)",
          weight: 1.5,
          dashArray: "2, 3",
          interactive: false,
        }).addTo(layerParallaxVectors);
        L.circleMarker(raw, {
          radius: 3,
          color: "rgba(142, 174, 186, 0.85)",
          weight: 1,
          fill: false,
          interactive: false,
        }).addTo(layerRawFootprints);
      });
    }

    // 3. Forward trajectories
    if (state.layers.motion && Array.isArray(data.trajectories)) {
      data.trajectories.slice(0, maxCells).forEach((traj) => {
        if (!traj.path || traj.path.length < 2) return;
        const pts = traj.path.map(([lon, lat]) => [lat, lon]);
        L.polyline(pts, {
          color: "rgba(201, 168, 124, 0.8)",
          weight: 1.5,
          dashArray: "2, 4",
        }).bindTooltip(
          `${traj.speed_kmh} กม./ชม. · ${compassThai(traj.direction_deg)}`,
          { sticky: true, className: "hud-tooltip" }
        ).addTo(layerMotionVectors);
        L.circleMarker(pts[pts.length - 1], {
          radius: 2.5,
          color: "rgba(201, 168, 124, 0.9)",
          fillOpacity: 0.8,
          interactive: false,
        }).addTo(layerMotionVectors);
      });
    }

    // 4. Impact zones (projected landfall + ETA)
    if (state.layers.impacts && data.impact_zones && data.impact_zones.features) {
      data.impact_zones.features.slice(0, maxCells).forEach((feat) => {
        const props = feat.properties || {};
        if (state.layers.warningOnly && (props.p_within_30min || 0) < 0.5 && !(props.rain_rate_mm_hr > 0)) return;
        const geometry = state.layers.smooth ? smoothGeometry(feat.geometry, 2) : feat.geometry;
        const layer = L.geoJSON({ ...feat, geometry }, {
          style: {
            color: "rgba(222, 122, 94, 0.8)",
            weight: 1.2,
            dashArray: "5, 4",
            fillColor: "rgba(222, 122, 94, 0.12)",
            fillOpacity: 1,
          },
        });
        const p30 = props.p_within_30min == null ? "—" : `${Math.round(props.p_within_30min * 100)}%`;
        layer.bindTooltip(
          `<div class="tooltip-title">พื้นที่คาดฝนตก · ${props.object_id}</div>
           <div class="tooltip-row"><span>คาดถึง</span> <strong>${props.eta_th || "—"}</strong></div>
           <div class="tooltip-row"><span>ช่วงเวลา</span> <strong>${(props.eta_window_th || []).join(" – ") || "—"}</strong></div>
           <div class="tooltip-row"><span>โอกาสฝน 30 น.</span> <strong>${p30}</strong></div>
           <div class="tooltip-row"><span>ความเร็วเมฆ</span> <strong>${props.speed_kmh ?? "—"} กม./ชม.</strong></div>`,
          { sticky: true, className: "hud-tooltip" }
        );
        layer.on("click", (e) => {
          L.DomEvent.stopPropagation(e);
          const c = props.target_center;
          if (c && c.length === 2) lockTargetReticle(c[1], c[0]);
        });
        layer.addTo(layerImpactZones);
      });
    }
  }

  // Satellite cloud deck as a soft canvas overlay under the weather vectors.
  function renderSatelliteClouds(data) {
    if (satelliteOverlay && map.hasLayer(satelliteOverlay)) map.removeLayer(satelliteOverlay);
    satelliteOverlay = null;
    if (!state.layers.satellite || !data) return;

    const objects = (data.doc && data.doc.objects) || [];
    const footprints = (data.footprints && data.footprints.features) || [];
    if (!objects.length && !footprints.length) return;

    const bounds = L.latLngBounds([]);
    footprints.forEach((f) => extendBoundsWithGeometry(bounds, f.geometry));
    if (!bounds.isValid()) {
      objects.forEach((o) => {
        if (o.geometry) bounds.extend([o.geometry.coordinates[1], o.geometry.coordinates[0]]);
      });
    }
    if (!bounds.isValid()) return;
    bounds.pad(0.15);

    const canvas = document.createElement("canvas");
    canvas.width = 1024;
    canvas.height = 1024;
    const ctx = canvas.getContext("2d");
    const sw = bounds.getSouth(), ne = bounds.getNorth();
    const ww = bounds.getWest(), ee = bounds.getEast();
    const toPx = (lat, lon) => ({
      x: ((lon - ww) / (ee - ww)) * canvas.width,
      y: ((ne - lat) / (ne - sw)) * canvas.height,
    });

    const isDark = initialTheme() === "dark";
    const fpById = new Map();
    footprints.forEach((f) => {
      const oid = f.id || (f.properties && f.properties.object_id);
      if (oid) fpById.set(oid, f);
    });

    const sorted = [...objects].sort((a, b) => {
      const ha = (a.cloud_top && a.cloud_top.cloud_top_height_km) || 0;
      const hb = (b.cloud_top && b.cloud_top.cloud_top_height_km) || 0;
      return hb - ha;
    }).slice(0, 140);

    ctx.save();
    ctx.filter = "blur(12px)";
    sorted.forEach((obj) => {
      const feat = fpById.get(obj.object_id);
      if (!feat || !feat.geometry) return;
      const minBt = (obj.cloud_top && obj.cloud_top.min_bt_10p4) ?? 250;
      const coldness = Math.max(0, Math.min(1, (273 - minBt) / 60));
      const rings = feat.geometry.type === "Polygon" ? feat.geometry.coordinates : [];
      rings.forEach((origRing) => {
        const ring = state.layers.smooth ? chaikinSmoothRing(origRing, 2) : origRing;
        ctx.beginPath();
        ring.forEach((pt, idx) => {
          const px = toPx(pt[1], pt[0]);
          if (idx === 0) ctx.moveTo(px.x, px.y);
          else ctx.lineTo(px.x, px.y);
        });
        ctx.closePath();
        const alpha = isDark ? 0.10 + coldness * 0.14 : 0.08 + coldness * 0.11;
        ctx.fillStyle = isDark ? `rgba(214, 230, 245, ${alpha})` : `rgba(70, 90, 112, ${alpha})`;
        ctx.fill();
      });
    });
    ctx.restore();

    // Soft halos at cell centres, stretched along the motion vector.
    ctx.save();
    ctx.filter = "blur(16px)";
    sorted.slice(0, 80).forEach((obj) => {
      if (!obj.geometry) return;
      const [lon, lat] = obj.geometry.coordinates;
      const c = toPx(lat, lon);
      const motion = obj.motion || {};
      const speed = motion.speed_ms || 0;
      const dir = (((motion.direction_deg || 0) - 90) * Math.PI) / 180;
      const minBt = (obj.cloud_top && obj.cloud_top.min_bt_10p4) ?? 250;
      const coldness = Math.max(0, Math.min(1, (273 - minBt) / 60));
      const h = (obj.cloud_top && obj.cloud_top.cloud_top_height_km) || 6;
      const r = 14 + (h / 14) * 24;
      const radius = r * (1.3 + coldness);
      const ax = c.x + Math.cos(dir) * speed * 2;
      const ay = c.y + Math.sin(dir) * speed * 2;
      const g = ctx.createRadialGradient(c.x, c.y, r * 0.2, ax, ay, radius);
      const a = isDark ? 0.10 + coldness * 0.10 : 0.08 + coldness * 0.08;
      g.addColorStop(0, isDark ? `rgba(236, 244, 255, ${a})` : `rgba(70, 90, 112, ${a})`);
      g.addColorStop(0.5, isDark ? `rgba(206, 224, 244, ${a * 0.6})` : `rgba(95, 115, 140, ${a * 0.6})`);
      g.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(ax, ay, radius, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.restore();

    satelliteOverlay = L.imageOverlay(canvas.toDataURL("image/png"), bounds, {
      opacity: state.satelliteOpacity,
      pane: "satellitePane",
      interactive: false,
    }).addTo(map);
  }

  // Lat/lon grid for orientation; redrawn on pan/zoom.
  function renderGraticule() {
    layerGraticule.clearLayers();
    if (!map || !state.layers.graticule) return;
    const b = map.getBounds().pad(0.05);
    const step = map.getZoom() >= 8 ? 1 : 2;
    const style = {
      color: "rgba(156, 147, 133, 0.35)",
      weight: 0.7,
      opacity: 0.8,
      dashArray: "3, 5",
      interactive: false,
    };
    const label = (latlng, text) => L.marker(latlng, {
      pane: "graticulePane",
      interactive: false,
      icon: L.divIcon({ className: "graticule-label", html: text, iconSize: [30, 12] }),
    }).addTo(layerGraticule);

    for (let lat = Math.ceil(b.getSouth() / step) * step; lat <= b.getNorth(); lat += step) {
      L.polyline([[lat, b.getWest()], [lat, b.getEast()]], { ...style, pane: "graticulePane" }).addTo(layerGraticule);
      label([lat, b.getWest() + (b.getEast() - b.getWest()) * 0.02], `${lat}°`);
    }
    for (let lon = Math.ceil(b.getWest() / step) * step; lon <= b.getEast(); lon += step) {
      L.polyline([[b.getSouth(), lon], [b.getNorth(), lon]], { ...style, pane: "graticulePane" }).addTo(layerGraticule);
      label([b.getNorth() - (b.getNorth() - b.getSouth()) * 0.02, lon], `${lon}°`);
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
    const when = scanDate(scanItem);
    dom.timelineScrubber.value = state.currentScanIndex;
    dom.sliderStampDisplay.textContent = displayClock(when);
    dom.sliderStepDesc.textContent = "สแกนจากดาวเทียม Himawari-9 AHI Band 13";
    dom.sliderModeBadge.textContent = state.currentScanIndex >= latestObservedIndex(state.scans) ? "สแกนล่าสุด" : "ย้อนหลัง";
    dom.sliderModeBadge.dataset.mode = "observed";

    try {
      const res = await fetch(`/api/scans/${scanItem.stamp}`);
      if (!res.ok) throw new Error(`Failed to load scan (${res.status})`);
      const data = await res.json();
      state.scanData = data;

      // Update top telemetry
      const summary = data.summary || {};
      dom.telScanTime.textContent = displayClock(scanDate({ scan_time: data.scan_time }));
      dom.telActiveCells.textContent = summary.total_objects != null ? summary.total_objects : "—";
      dom.telWarnings.textContent = summary.warning_count != null ? summary.warning_count : "—";
      hideAppState();
      setDataStatus("live", "ข้อมูลสด");

      renderMapLayers(data);
      if (state.fitPending) {
        revealScanBounds(data, true);
        state.fitPending = false;
      }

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

    dom.stageSection.hidden = true;
    try {
      const res = await fetch("/api/monitor");
      if (!res.ok) throw new Error(`Monitor fetch failed (${res.status})`);
      const mon = await res.json();
      const latest = (mon && mon.latest) || {};

      if (!mon.available) {
        dom.modalTotalLatency.textContent = "ไม่มีข้อมูล";
      } else {
        dom.modalTotalLatency.textContent = latest.latency_s != null ? `${latest.latency_s} s` : "—";
        dom.modalActiveTracks.textContent = latest.n_objects != null ? `${latest.n_objects} เซลล์` : "—";
        dom.modalOnsetWarnings.textContent = latest.n_warnings != null ? `${latest.n_warnings} จุด` : "—";
        const scanWhen = latest.scan_time ? new Date(latest.scan_time) : null;
        dom.modalBoundaryStatus.textContent = scanWhen && !Number.isNaN(scanWhen.getTime())
          ? thaiDateClock(scanWhen)
          : (latest.scan_time || "—");
        dom.modalBoundaryStatus.title = latest.scan_time || "";
      }

      dom.boundaryLogTerminal.innerHTML = "";
      const detailKeys = Object.keys(latest);
      if (!mon.available || !detailKeys.length) {
        const l = document.createElement("div");
        l.className = "log-line";
        l.dataset.tone = "ok";
        l.textContent = "ไม่พบไฟล์ monitor.csv สำหรับรอบนี้";
        dom.boundaryLogTerminal.appendChild(l);
      } else {
        detailKeys.forEach((k) => {
          const v = latest[k];
          if (v === "" || v == null) return;
          const when = (k === "scan_time" || k === "generated_at" || k === "processed_at") ? new Date(v) : null;
          const shown = when && !Number.isNaN(when.getTime()) ? displayClock(when) : v;
          const l = document.createElement("div");
          l.className = "log-line";
          l.textContent = `${k}: ${shown}`;
          dom.boundaryLogTerminal.appendChild(l);
        });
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
  // Dataset switcher & monitor telemetry
  // --------------------------------------------------------------------------
  async function loadDatasets() {
    try {
      const res = await fetch("/api/datasets");
      if (!res.ok) return;
      const data = await res.json();
      state.datasets = Array.isArray(data.datasets) ? data.datasets : [];
      state.currentDataset = data.current || null;
      updateDatasetButton();
    } catch (err) {
      console.error("[Dataset] Error:", err);
    }
  }

  function updateDatasetButton() {
    const ds = state.datasets.find((d) => d.id === state.currentDataset);
    dom.datasetName.textContent = ds ? (ds.is_real ? "ข้อมูลจริง" : "ข้อมูลจำลอง") : "ชุดข้อมูล";
    dom.btnDatasetSwitch.dataset.real = String(ds ? ds.is_real : true);
    dom.btnDatasetSwitch.title = ds ? `สลับชุดข้อมูล · ปัจจุบัน: ${ds.name}` : "สลับชุดข้อมูล";
    dom.btnDatasetSwitch.setAttribute("aria-label", dom.btnDatasetSwitch.title);
  }

  async function switchDataset() {
    if (state.datasets.length < 2) return;
    const idx = state.datasets.findIndex((d) => d.id === state.currentDataset);
    const next = state.datasets[(idx + 1) % state.datasets.length];
    if (!next) return;
    dom.btnDatasetSwitch.disabled = true;
    try {
      const res = await fetch(`/api/datasets/${encodeURIComponent(next.id)}`, { method: "POST" });
      if (!res.ok) throw new Error(`Switch failed (${res.status})`);
      state.currentDataset = next.id;
      updateDatasetButton();
      state.fitPending = true;
      stopPlayback();
      state.scans = [];
      state.lastStampsKey = "";
      state.currentScanIndex = 0;
      state.scanData = null;
      clearLiveView();
      await loadScans();
    } catch (err) {
      console.error("[Dataset] Error:", err);
      dom.datasetName.textContent = "สลับไม่สำเร็จ";
      setTimeout(updateDatasetButton, 2000);
    } finally {
      dom.btnDatasetSwitch.disabled = false;
    }
  }

  async function loadMonitorStats() {
    try {
      const res = await fetch("/api/monitor");
      if (!res.ok) return;
      const mon = await res.json();
      const latest = (mon && mon.latest) || {};
      dom.telLatency.textContent = mon.available && latest.latency_s != null ? `${latest.latency_s}s` : "—";
    } catch (err) {
      // Latency stays unknown; the scan view is unaffected.
    }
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
    dom.btnMap3d.addEventListener("click", () => setMapMode(state.mapMode === "3d" ? "2d" : "3d"));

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

    dom.btnDatasetSwitch.addEventListener("click", switchDataset);

    const layerBindings = [
      [dom.btnLayerFootprints, "footprints"],
      [dom.btnLayerSatellite, "satellite"],
      [dom.btnLayerParallax, "parallax"],
      [dom.btnLayerMotion, "motion"],
      [dom.btnLayerImpacts, "impacts"],
      [dom.btnLayerGraticule, "graticule"],
      [dom.btnToggleSmooth, "smooth"],
      [dom.btnFilterWarning, "warningOnly"],
    ];
    layerBindings.forEach(([btn, key]) => {
      btn.addEventListener("click", () => {
        const next = !state.layers[key];
        state.layers[key] = next;
        btn.setAttribute("aria-pressed", String(next));
        if (key === "satellite") {
          dom.opacityRow.hidden = !next;
        }
        if (key === "graticule") {
          renderGraticule();
        } else {
          renderMapLayers(state.scanData);
        }
        saveMapConfig();
      });
    });

    dom.sliderCloudOpacity.addEventListener("input", (e) => {
      const pct = parseInt(e.target.value, 10);
      state.satelliteOpacity = pct / 100;
      dom.lblCloudOpacity.textContent = `${pct}%`;
      if (satelliteOverlay) satelliteOverlay.setOpacity(state.satelliteOpacity);
      saveMapConfig();
    });

    dom.btnToggleLegend.addEventListener("click", () => {
      const collapsed = dom.legendCard.classList.toggle("collapsed");
      dom.btnToggleLegend.setAttribute("aria-expanded", String(!collapsed));
      saveMapConfig();
    });

    dom.btnCloseInspector.addEventListener("click", closeInspector);

    dom.btnExportCsv.addEventListener("click", exportTrackCsv);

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
    dom.lblZoneStart.textContent = "เริ่ม —";
    dom.lblZoneEnd.textContent = "— รอบ";
    dom.sliderStampDisplay.textContent = "—";
    dom.sliderStepDesc.textContent = "—";
    dom.sliderModeBadge.textContent = "—";
    dom.sliderModeBadge.removeAttribute("data-mode");
  }

  function applyScans(scans) {
    state.scans = scans;
    state.lastStampsKey = timestampsKey(scans);
    dom.timelineScrubber.max = Math.max(0, scans.length - 1);
    const latestIdx = latestObservedIndex(scans);
    dom.lblNowMarker.textContent = `NOW ${thaiDateClock(scanDate(scans[latestIdx]))}`;
    dom.lblZoneStart.textContent = `เริ่ม ${thaiDateClock(scanDate(scans[0]))}`;
    dom.lblZoneEnd.textContent = `${scans.length} รอบ`;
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
    loadMapConfig();
    state.fitPending = !state.savedView;
    applyTheme(initialTheme());
    initMap();
    setupEventListeners();
    applyStoredControls();
    setTimelineEnabled(false);
    loadDatasets();
    loadMonitorStats();
    await loadScans();
    if (state.mapMode === "3d") setMapMode("3d");
  }

  // Run on DOM ready
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
