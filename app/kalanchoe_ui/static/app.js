(() => {
  const I18N = window.KalanchI18n;
  const t = (key, params) => I18N.t(key, params);

  const state = {
    // Direct Flower Analysis state
    selectedFile: null,
    selectedPreviewUrl: null,
    lastResult: null,
    history: [],
    statusData: null,
    stagingItems: null,
    presentationMode: false,

    // Optical Module state
    optSourceMode: "upload", // "upload" | "camera"
    optStatusKey: "optical.statusReady",
    optSession: null,
    optActiveFile: null,
    optViewMode: "processed", // "original" | "processed" | "compare"
    optZoom: 1.0,
    optPanX: 0,
    optPanY: 0,
    optDragging: false,
    optDragStartX: 0,
    optDragStartY: 0,
    calProfile: null,
    calHistory: [],
    pendingCalAction: null,

    // WebRTC Camera state
    cameraStream: null,
    cameraCaptures: [],
    activeCaptureId: null,
    lastCameraErrorKeys: null,
  };

  const els = {
    appShell: document.getElementById("appShell"),
    btnLangSwitch: document.getElementById("btnLangSwitch"),
    legendItems: document.getElementById("legendItems"),
    modelWarning: document.getElementById("modelWarning"),
    modelBadge: document.getElementById("modelBadge"),
    btnPresentation: document.getElementById("btnPresentation"),
    btnSettingsPresentation: document.getElementById("btnSettingsPresentation"),
    btnReloadModel: document.getElementById("btnReloadModel"),

    // Dashboard KPIs
    dashModelVal: document.getElementById("dashModelVal"),
    dashModelSub: document.getElementById("dashModelSub"),
    dashDatasetVal: document.getElementById("dashDatasetVal"),
    dashDatasetSub: document.getElementById("dashDatasetSub"),
    dashHistoryVal: document.getElementById("dashHistoryVal"),
    btnDashToOptical: document.getElementById("btnDashToOptical"),
    btnDashToAnalysis: document.getElementById("btnDashToAnalysis"),
    btnDashToPerformance: document.getElementById("btnDashToPerformance"),

    // Optical Module — Acquisition Console
    optStatusChip: document.getElementById("optStatusChip"),
    btnModeUpload: document.getElementById("btnModeUpload"),
    btnModeCamera: document.getElementById("btnModeCamera"),
    paneUpload: document.getElementById("paneUpload"),
    paneCamera: document.getElementById("paneCamera"),
    optDropzone: document.getElementById("optDropzone"),
    optFileInput: document.getElementById("optFileInput"),
    optDropEmpty: document.getElementById("optDropEmpty"),
    optFileLoaded: document.getElementById("optFileLoaded"),
    optFileBadge: document.getElementById("optFileBadge"),
    btnOptChooseFile: document.getElementById("btnOptChooseFile"),
    btnOptReplace: document.getElementById("btnOptReplace"),
    btnOptClear: document.getElementById("btnOptClear"),
    optProgress: document.getElementById("optProgress"),
    optProgressText: document.getElementById("optProgressText"),

    // Optical Module — Camera
    cameraVideo: document.getElementById("cameraVideo"),
    cameraCanvas: document.getElementById("cameraCanvas"),
    cameraReticle: document.getElementById("cameraReticle"),
    cameraPlaceholder: document.getElementById("cameraPlaceholder"),
    cameraErrorBox: document.getElementById("cameraErrorBox"),
    cameraErrorTitle: document.getElementById("cameraErrorTitle"),
    cameraErrorMsg: document.getElementById("cameraErrorMsg"),
    btnCameraFallbackUpload: document.getElementById("btnCameraFallbackUpload"),
    btnCamStart: document.getElementById("btnCamStart"),
    btnCamCapture: document.getElementById("btnCamCapture"),
    btnCamStop: document.getElementById("btnCamStop"),
    captureStripWrap: document.getElementById("captureStripWrap"),
    captureStrip: document.getElementById("captureStrip"),
    btnCamClearCaptures: document.getElementById("btnCamClearCaptures"),

    // Optical Module — Preprocessing controls, calibration & samples
    chkWhiteBalance: document.getElementById("chkWhiteBalance"),
    chkBrightness: document.getElementById("chkBrightness"),
    chkContrast: document.getElementById("chkContrast"),
    chkDenoise: document.getElementById("chkDenoise"),
    chkLensUndistort: document.getElementById("chkLensUndistort"),
    chkIllumNorm: document.getElementById("chkIllumNorm"),
    chkSharpen: document.getElementById("chkSharpen"),
    btnOptReprocess: document.getElementById("btnOptReprocess"),
    calStatusPill: document.getElementById("calStatusPill"),
    calFileInput: document.getElementById("calFileInput"),
    btnCalWbCard: document.getElementById("btnCalWbCard"),
    btnCalColorChart: document.getElementById("btnCalColorChart"),
    btnCalIllum: document.getElementById("btnCalIllum"),
    btnCalCamera: document.getElementById("btnCalCamera"),
    btnCalReset: document.getElementById("btnCalReset"),
    calFeedback: document.getElementById("calFeedback"),
    calSummaryGrid: document.getElementById("calSummaryGrid"),
    calHistoryList: document.getElementById("calHistoryList"),
    optSamplesBox: document.getElementById("optSamplesBox"),
    optSamplesRow: document.getElementById("optSamplesRow"),

    // Optical Module — Inspection Viewport & Telemetry
    optSessionMeta: document.getElementById("optSessionMeta"),
    optViewport: document.getElementById("optViewport"),
    optViewportEmpty: document.getElementById("optViewportEmpty"),
    optPanStage: document.getElementById("optPanStage"),
    optDisplayImg: document.getElementById("optDisplayImg"),
    optModeBadge: document.getElementById("optModeBadge"),
    optCompareStage: document.getElementById("optCompareStage"),
    optCompareBefore: document.getElementById("optCompareBefore"),
    optCompareAfter: document.getElementById("optCompareAfter"),
    compareBeforeClip: document.getElementById("compareBeforeClip"),
    compareDivider: document.getElementById("compareDivider"),
    compareSlider: document.getElementById("compareSlider"),
    btnViewOriginal: document.getElementById("btnViewOriginal"),
    btnViewProcessed: document.getElementById("btnViewProcessed"),
    btnViewCompare: document.getElementById("btnViewCompare"),
    btnZoomOut: document.getElementById("btnZoomOut"),
    btnZoomIn: document.getElementById("btnZoomIn"),
    btnZoomFit: document.getElementById("btnZoomFit"),
    zoomLabel: document.getElementById("zoomLabel"),
    optTelemetry: document.getElementById("optTelemetry"),
    optQualityBanner: document.getElementById("optQualityBanner"),
    optQualityDot: document.getElementById("optQualityDot"),
    optQualityLabel: document.getElementById("optQualityLabel"),
    optQualitySummary: document.getElementById("optQualitySummary"),
    optQualityScore: document.getElementById("optQualityScore"),
    optMetricsGrid: document.getElementById("optMetricsGrid"),
    optAdviceList: document.getElementById("optAdviceList"),
    optOpsLog: document.getElementById("optOpsLog"),
    chkSendProcessed: document.getElementById("chkSendProcessed"),
    btnSendToAI: document.getElementById("btnSendToAI"),

    // Direct Flower Analysis
    dropzone: document.getElementById("dropzone"),
    dropzoneEmpty: document.getElementById("dropzoneEmpty"),
    fileInput: document.getElementById("fileInput"),
    btnChooseFile: document.getElementById("btnChooseFile"),
    previewStage: document.getElementById("previewStage"),
    previewImage: document.getElementById("previewImage"),
    previewMeta: document.getElementById("previewMeta"),
    scanOverlay: document.getElementById("scanOverlay"),
    scanStatusText: document.getElementById("scanStatusText"),
    btnAnalyze: document.getElementById("btnAnalyze"),
    btnReset: document.getElementById("btnReset"),
    samplesBox: document.getElementById("samplesBox"),
    samplesRow: document.getElementById("samplesRow"),
    resultPlaceholder: document.getElementById("resultPlaceholder"),
    resultContent: document.getElementById("resultContent"),
    reliabilityBar: document.getElementById("reliabilityBar"),
    reliabilityText: document.getElementById("reliabilityText"),
    latencyChip: document.getElementById("latencyChip"),
    opticalContextStrip: document.getElementById("opticalContextStrip"),
    optCtxBadge: document.getElementById("optCtxBadge"),
    ctxOrigImg: document.getElementById("ctxOrigImg"),
    ctxProcImg: document.getElementById("ctxProcImg"),
    diagnosisHero: document.getElementById("diagnosisHero"),
    heroCondition: document.getElementById("heroCondition"),
    heroSubdetail: document.getElementById("heroSubdetail"),
    confidenceBadge: document.getElementById("confidenceBadge"),
    confValue: document.getElementById("confValue"),
    factMainTile: document.getElementById("factMainTile"),
    factMainColor: document.getElementById("factMainColor"),
    factAdditionalColors: document.getElementById("factAdditionalColors"),
    factCondition: document.getElementById("factCondition"),
    countingPanel: document.getElementById("countingPanel"),
    colorSummaryBanner: document.getElementById("colorSummaryBanner"),
    totalFlowersBadge: document.getElementById("totalFlowersBadge"),
    annotatedFlowersImg: document.getElementById("annotatedFlowersImg"),
    countsGrid: document.getElementById("countsGrid"),
    detectionsListWrap: document.getElementById("detectionsListWrap"),
    detectionsChips: document.getElementById("detectionsChips"),
    btnSaveYolo: document.getElementById("btnSaveYolo"),
    yoloSaveStatus: document.getElementById("yoloSaveStatus"),
    multiDetectSection: document.getElementById("multiDetectSection"),
    multiDetectTitle: document.getElementById("multiDetectTitle"),
    multiDetectGrid: document.getElementById("multiDetectGrid"),
    uncertaintyBox: document.getElementById("uncertaintyBox"),
    uncertaintyList: document.getElementById("uncertaintyList"),
    resultExplanation: document.getElementById("resultExplanation"),
    roiPanel: document.getElementById("roiPanel"),
    roiStatsChip: document.getElementById("roiStatsChip"),
    roiOverlayImg: document.getElementById("roiOverlayImg"),
    roiIsolatedWrap: document.getElementById("roiIsolatedWrap"),
    roiIsolatedImg: document.getElementById("roiIsolatedImg"),
    probSectionTitle: document.getElementById("probSectionTitle"),
    probBars: document.getElementById("probBars"),
    techGrid: document.getElementById("techGrid"),

    // History, Dataset, Performance, Settings
    historyEmpty: document.getElementById("historyEmpty"),
    historyStrip: document.getElementById("historyStrip"),
    btnClearHistory: document.getElementById("btnClearHistory"),
    stageForm: document.getElementById("stageForm"),
    stageLicense: document.getElementById("stageLicense"),
    stageFeedback: document.getElementById("stageFeedback"),
    stagingList: document.getElementById("stagingList"),
    btnRefreshStaging: document.getElementById("btnRefreshStaging"),
    scienceDisclaimer: document.getElementById("scienceDisclaimer"),
    scienceArchBadge: document.getElementById("scienceArchBadge"),
    scienceMetricsContainer: document.getElementById("scienceMetricsContainer"),
    opticalBenchmarkContainer: document.getElementById("opticalBenchmarkContainer"),
    hardwareCompatContainer: document.getElementById("hardwareCompatContainer"),
  };

  function setOptStatus(key) {
    state.optStatusKey = key;
    els.optStatusChip.textContent = t(key);
  }

  // -------------------------------------------------------------------------
  // Live Zero-Reload Re-Translation of All Dynamic Views
  // -------------------------------------------------------------------------
  function refreshDynamicTranslations() {
    // Presentation toggle button
    els.btnPresentation.textContent = state.presentationMode
      ? t("header.exitPresentation")
      : t("header.presentationMode");

    // Optical status & camera button state
    els.optStatusChip.textContent = t(state.optStatusKey);
    els.btnCamStart.textContent = state.cameraStream ? t("optical.btnCamActive") : t("optical.btnCamStart");
    if (state.lastCameraErrorKeys && !els.cameraErrorBox.classList.contains("hidden")) {
      els.cameraErrorTitle.textContent = t(state.lastCameraErrorKeys.titleKey);
      els.cameraErrorMsg.textContent = t(state.lastCameraErrorKeys.msgKey);
    }

    // Default staging license field if user hasn't edited it
    if (els.stageLicense) {
      const val = els.stageLicense.value.trim();
      if (val === "User-contributed (GEPIT)" || val === "Contribuição do usuário (GEPIT)" || val === "") {
        els.stageLicense.value = t("dataset.defaultLicense");
      }
    }

    // Re-render all dynamic sections cleanly without touching streams or active work
    if (state.statusData) renderStatusDrivenViews(state.statusData);
    if (state.calProfile) renderCalibrationState(state.calProfile, state.calHistory);
    if (state.optSession) renderOpticalSession(state.optSession);
    if (state.cameraCaptures.length > 0) renderCaptureStrip();
    if (state.lastResult) renderResult(state.lastResult);
    renderHistory();
    if (state.stagingItems !== null) renderStagingList(state.stagingItems);
  }

  // -------------------------------------------------------------------------
  // Navigation & Global Controls
  // -------------------------------------------------------------------------
  function switchTab(target) {
    document.querySelectorAll(".nav-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === target);
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${target}`);
    });
    if (target === "dataset") loadStagingQueue();
    if (target !== "optical" && state.cameraStream) {
      stopCameraStream();
    }
  }

  function togglePresentationMode() {
    state.presentationMode = !state.presentationMode;
    els.appShell.classList.toggle("presentation-mode", state.presentationMode);
    els.btnPresentation.classList.toggle("active-mode", state.presentationMode);
    els.btnPresentation.textContent = state.presentationMode
      ? t("header.exitPresentation")
      : t("header.presentationMode");
    if (state.presentationMode) {
      switchTab("optical");
    }
  }

  function setupNavigation() {
    if (els.btnLangSwitch) {
      els.btnLangSwitch.addEventListener("click", () => {
        I18N.toggleLanguage();
      });
    }

    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    els.btnDashToOptical.addEventListener("click", () => switchTab("optical"));
    els.btnDashToAnalysis.addEventListener("click", () => switchTab("analysis"));
    els.btnDashToPerformance.addEventListener("click", () => switchTab("performance"));

    els.btnPresentation.addEventListener("click", togglePresentationMode);
    if (els.btnSettingsPresentation) {
      els.btnSettingsPresentation.addEventListener("click", togglePresentationMode);
    }

    els.btnReloadModel.addEventListener("click", async () => {
      els.btnReloadModel.disabled = true;
      els.btnReloadModel.textContent = t("settings.btnReloading");
      try {
        await fetch("/api/reload-model", { method: "POST" });
        await loadStatus();
        els.btnReloadModel.textContent = t("settings.btnReloaded");
        setTimeout(() => {
          els.btnReloadModel.textContent = t("settings.btnReload");
          els.btnReloadModel.disabled = false;
        }, 1200);
      } catch (err) {
        alert(t("settings.reloadError", { msg: err.message }));
        els.btnReloadModel.textContent = t("settings.btnReload");
        els.btnReloadModel.disabled = false;
      }
    });
  }

  // -------------------------------------------------------------------------
  // Platform Status, Legend, Samples, Dashboard & Hardware Compatibility
  // -------------------------------------------------------------------------
  async function loadStatus() {
    const res = await fetch("/api/status");
    const data = await res.json();
    state.statusData = data;
    renderStatusDrivenViews(data);
  }

  function renderStatusDrivenViews(data) {
    els.modelBadge.textContent = data.model_loaded
      ? t("analysis.modelBadgeText", { arch: data.arch, epoch: data.checkpoint_epoch })
      : t("analysis.modelNotTrained");
    els.scienceDisclaimer.textContent = t("performance.disclaimerText");
    els.scienceArchBadge.textContent = data.arch || "ColorAwareMobileNetV3";

    if (!data.model_loaded) {
      els.modelWarning.textContent = t("legend.modelMissing");
      els.modelWarning.classList.remove("hidden");
    } else {
      els.modelWarning.classList.add("hidden");
    }

    // Dashboard KPIs
    els.dashModelVal.textContent = data.model_loaded
      ? t("dashboard.kpiModelLoaded", { epoch: data.checkpoint_epoch })
      : t("dashboard.kpiModelNotTrained");
    els.dashModelSub.textContent = `${data.arch} · ${data.device}`;
    const sr = (data.evaluation_summary && data.evaluation_summary.split_report) || {};
    const augTotal =
      (data.augmentation_summary && data.augmentation_summary.augmented_images_generated_total) ||
      sr.augmented_train_added ||
      0;
    const origTotal = sr.total_images || 0;
    const trainOrig = (sr.split_totals && sr.split_totals.train) || 0;
    els.dashDatasetVal.textContent = t("dashboard.kpiDatasetVal", { orig: origTotal, aug: augTotal });
    els.dashDatasetSub.textContent = t("dashboard.kpiDatasetSub", {
      trainOrig,
      trainTotal: trainOrig + augTotal,
    });
    els.dashHistoryVal.textContent = String(state.history.length);

    // Legend strip
    els.legendItems.innerHTML = "";
    (data.legend || []).forEach((item) => {
      const pill = document.createElement("span");
      pill.className = "legend-pill";
      pill.style.background = item.ui_color.soft_bg;
      pill.style.borderColor = item.ui_color.border;
      pill.style.color = item.ui_color.text;
      const colorLbl = I18N.translateColor(item.class_id, item.flower_color_label);
      const dispLbl = I18N.translateDisplayLabel(item.class_id, item.display_label);
      pill.innerHTML =
        `<span class="legend-swatch" style="background:${item.ui_color.primary}"></span>` +
        `${colorLbl} &rarr; <strong>${dispLbl}</strong>`;
      els.legendItems.appendChild(pill);
    });

    // Quick Demo buttons in BOTH Optical Module and Flower Analysis
    els.samplesRow.innerHTML = "";
    els.optSamplesRow.innerHTML = "";
    if (data.samples && data.samples.length > 0) {
      els.samplesBox.classList.remove("hidden");
      els.optSamplesBox.classList.remove("hidden");
      data.samples.forEach((sample) => {
        const sColor = I18N.translateColor(sample.class_id, sample.flower_color_label);

        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-btn";
        btn.innerHTML = `<span class="legend-swatch" style="background:${sample.ui_color}"></span>${sColor}`;
        btn.addEventListener("click", () => loadSampleForDirectAnalysis(sample));
        els.samplesRow.appendChild(btn);

        const optBtn = document.createElement("button");
        optBtn.type = "button";
        optBtn.className = "sample-btn";
        optBtn.innerHTML = `<span class="legend-swatch" style="background:${sample.ui_color}"></span>${sColor}`;
        optBtn.addEventListener("click", () => loadSampleIntoOptical(sample));
        els.optSamplesRow.appendChild(optBtn);
      });
    } else {
      els.samplesBox.classList.add("hidden");
      els.optSamplesBox.classList.add("hidden");
    }

    renderScientificMetrics(data.evaluation_summary);
    renderOpticalBenchmark(data.optical_benchmark);
    renderHardwareCompatibility(data.hardware_compatibility);
  }

  function renderOpticalBenchmark(bench) {
    if (!els.opticalBenchmarkContainer) return;
    if (!bench) {
      els.opticalBenchmarkContainer.innerHTML = `<p class="helper-copy">Run <code>python scripts/kalanchai_benchmark_optical.py</code> to populate optical calibration and benchmark metrics.</p>`;
      return;
    }
    const comp = bench.comparison || {};
    const optEval = comp.optimized_optical_plus_flower_first || {};
    const oq = optEval.optical_quality_summary || {};
    const cal = bench.calibration_validation || {};
    const wb = cal.white_balance_neutral_card || {};
    const ill = cal.illumination_flatfield || {};
    const ch = cal.color_chart_6patch || {};
    const cb = cal.camera_checkerboard_intrinsics || {};
    const da = bench.dataset_audit_summary || {};
    const pw = optEval.key_pairwise_confusions || {};
    const tiers = da.optical_quality_tiers || {};

    els.opticalBenchmarkContainer.innerHTML = `
      <div class="metric-kv-grid">
        <div class="fact-tile">
          <span class="fact-label">${t("performance.optBenchTestAcc")}</span>
          <strong class="fact-value">${((optEval.accuracy || 0) * 100).toFixed(1)}% (${optEval.correct_count || 0}/${optEval.num_samples || 0}) &middot; F1 ${((optEval.macro_f1 || 0) * 100).toFixed(1)}%</strong>
        </div>
        <div class="fact-tile" style="border-color:#0f766e; background:#f0fdfa">
          <span class="fact-label">${t("performance.optBenchColorDrift")}</span>
          <strong class="fact-value" style="color:#0f766e">&Delta;ab ${oq.mean_cielab_delta_ab ?? 0} / ${oq.max_cielab_delta_ab ?? 0}</strong>
        </div>
        <div class="fact-tile">
          <span class="fact-label">${t("performance.optBenchWbVal")}</span>
          <strong class="fact-value">${wb.before_delta_ab ?? "—"} &rarr; ${wb.after_delta_ab ?? "—"}</strong>
        </div>
        <div class="fact-tile">
          <span class="fact-label">${t("performance.optBenchIllumVal")}</span>
          <strong class="fact-value">${ill.before_uniformity ?? "—"} &rarr; ${ill.after_uniformity ?? "—"}</strong>
        </div>
        <div class="fact-tile">
          <span class="fact-label">${t("performance.optBenchChartVal")}</span>
          <strong class="fact-value">&Delta;ab ${ch.before_delta_ab ?? "—"} &rarr; ${ch.after_delta_ab ?? "—"}</strong>
        </div>
        <div class="fact-tile">
          <span class="fact-label">${t("performance.optBenchCheckerVal")}</span>
          <strong class="fact-value">${cb.corners_found ?? 0} corners &middot; err ${cb.grid_regularity_error_px ?? "—"}px</strong>
        </div>
        <div class="fact-tile">
          <span class="fact-label">${t("performance.optBenchDatasetAudit")}</span>
          <strong class="fact-value">${tiers.suitable ?? 0} OK / ${tiers.suitable_with_limitations ?? 0} warn / ${tiers.insufficient ?? 0} low (dups: ${(da.exact_duplicates || []).length} exact, ${(da.near_duplicates_hamming_le_4 || []).length} near)</strong>
        </div>
      </div>
      <div style="margin-top:10px">
        <div class="section-mini-title">${t("performance.optBenchPairwiseTitle")}</div>
        <ul class="science-list">
          <li><strong>${I18N.translateColor("red", "Red")} &harr; ${I18N.translateColor("orange", "Orange")}:</strong> ${pw.red_vs_orange ?? 0}</li>
          <li><strong>${I18N.translateColor("pink_magenta", "Pink/Magenta")} &harr; ${I18N.translateColor("red", "Red")}:</strong> ${pw.pink_vs_red ?? 0}</li>
          <li><strong>${I18N.translateColor("yellow", "Yellow")} &harr; ${I18N.translateColor("orange", "Orange")}:</strong> ${pw.yellow_vs_orange ?? 0}</li>
          <li><strong>${I18N.translateColor("white", "White")} &harr; ${I18N.translateColor("pink_magenta", "Pink")} / ${I18N.translateColor("yellow", "Yellow")}:</strong> ${pw.white_vs_pink_or_yellow ?? 0}</li>
        </ul>
      </div>
    `;
  }

  function renderHardwareCompatibility(hw) {
    if (!hw || !els.hardwareCompatContainer) return;
    const fut = hw.future_hardware_extension || {};
    els.hardwareCompatContainer.innerHTML = `
      <div class="hw-card">
        <div class="hw-head">
          <strong>${t("settings.hwCameraName")}</strong>
          <span class="hw-badge-ok">${t("settings.hwOperational")}</span>
        </div>
        <p class="history-sub" style="margin:0">${t("settings.hwCameraReq")}</p>
      </div>
      <div class="hw-card">
        <div class="hw-head">
          <strong>${t("settings.hwUploadName")}</strong>
          <span class="hw-badge-ok">${t("settings.hwOperational")}</span>
        </div>
        <p class="history-sub" style="margin:0">${t("settings.hwUploadReq")}</p>
      </div>
      <div class="hw-card" style="border-color:#fde68a; background:#fffbeb">
        <div class="hw-head">
          <strong>${t("settings.hwExtTitle")}</strong>
          <span class="hw-badge-future">${t("settings.hwFuture")}</span>
        </div>
        <p class="history-sub" style="margin:4px 0 6px">${t("settings.hwExtInterface")} <code>${fut.adapter_class || "HardwareCameraAdapter"}</code></p>
        <ul class="science-list" style="margin-bottom:8px">
          <li>${t("settings.hwTarget1")}</li>
          <li>${t("settings.hwTarget2")}</li>
          <li>${t("settings.hwTarget3")}</li>
        </ul>
        <p class="history-sub" style="margin:0; color:#92400e"><strong>${t("settings.hwDisclaimerLabel")}</strong> ${t("settings.hwDisclaimerText")}</p>
      </div>
    `;
  }

  // -------------------------------------------------------------------------
  // OPTICAL MODULE — ACQUISITION (UPLOAD + WEBRTC CAMERA)
  // -------------------------------------------------------------------------
  function setOpticalSourceMode(mode) {
    state.optSourceMode = mode;
    els.btnModeUpload.classList.toggle("active", mode === "upload");
    els.btnModeCamera.classList.toggle("active", mode === "camera");
    els.paneUpload.classList.toggle("hidden", mode !== "upload");
    els.paneCamera.classList.toggle("hidden", mode !== "camera");
    if (mode !== "camera" && state.cameraStream) {
      stopCameraStream();
    }
  }

  function getOpticalPreprocessFormFields() {
    return {
      lens_undistort: els.chkLensUndistort && els.chkLensUndistort.checked ? "true" : "false",
      white_balance: els.chkWhiteBalance.checked ? "true" : "false",
      illumination_norm: els.chkIllumNorm && els.chkIllumNorm.checked ? "true" : "false",
      brightness_norm: els.chkBrightness.checked ? "true" : "false",
      contrast_enhance: els.chkContrast.checked ? "true" : "false",
      denoise: els.chkDenoise.checked ? "true" : "false",
      sharpen_enhance: els.chkSharpen && els.chkSharpen.checked ? "true" : "false",
      resize_max_side: "1024",
    };
  }

  function validateClientImageFile(file) {
    if (!file) return t("optical.errNoFile");
    const allowedExt = /\.(jpg|jpeg|png|webp)$/i;
    const allowedMime = ["image/jpeg", "image/png", "image/webp"];
    if (!allowedExt.test(file.name || "") && !allowedMime.includes(file.type)) {
      return t("optical.errBadFormat");
    }
    if (file.size > 20 * 1024 * 1024) {
      return t("optical.errMaxSize");
    }
    return null;
  }

  async function prepareOpticalImage(file, sourceType) {
    const err = validateClientImageFile(file);
    if (err) {
      alert(err);
      return;
    }

    state.optActiveFile = file;
    els.optProgress.classList.remove("hidden");
    els.optProgressText.textContent = t("optical.progressPrepare");
    setOptStatus("optical.statusProcessing");

    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("source_type", sourceType);
      const opts = getOpticalPreprocessFormFields();
      Object.entries(opts).forEach(([k, v]) => fd.append(k, v));

      const res = await fetch("/api/optical/prepare", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Optical preparation failed.");

      state.optSession = data;
      els.optFileBadge.textContent = `${data.acquisition.original_filename} (${data.acquisition.width}×${data.acquisition.height})`;
      els.optDropEmpty.classList.add("hidden");
      els.optFileLoaded.classList.remove("hidden");
      els.btnOptReprocess.disabled = false;
      setOptStatus("optical.statusReadyAI");

      resetOpticalZoomPan();
      renderOpticalSession(data);
    } catch (e) {
      setOptStatus("optical.statusError");
      alert(t("optical.errPreparePrefix", { msg: e.message }));
    } finally {
      els.optProgress.classList.add("hidden");
    }
  }

  async function reprocessOpticalSession() {
    if (!state.optSession) return;
    els.optProgress.classList.remove("hidden");
    els.optProgressText.textContent = t("optical.progressReprocess");
    els.btnOptReprocess.disabled = true;
    try {
      const fd = new FormData();
      const opts = getOpticalPreprocessFormFields();
      Object.entries(opts).forEach(([k, v]) => fd.append(k, v));
      const res = await fetch(`/api/optical/reprocess/${state.optSession.session_id}`, {
        method: "POST",
        body: fd,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Reprocessing failed.");
      state.optSession = data;
      renderOpticalSession(data);
    } catch (e) {
      alert(t("optical.errReprocessPrefix", { msg: e.message }));
    } finally {
      els.optProgress.classList.add("hidden");
      els.btnOptReprocess.disabled = false;
    }
  }

  function clearOpticalSession() {
    state.optSession = null;
    state.optActiveFile = null;
    els.optFileInput.value = "";
    els.optDropEmpty.classList.remove("hidden");
    els.optFileLoaded.classList.add("hidden");
    els.btnOptReprocess.disabled = true;
    setOptStatus(state.cameraStream ? "optical.statusLiveCamera" : "optical.statusReady");
    els.optSessionMeta.textContent = t("optical.noSpecimenMeta");
    els.optViewportEmpty.classList.remove("hidden");
    els.optPanStage.classList.add("hidden");
    els.optCompareStage.classList.add("hidden");
    els.optTelemetry.classList.add("hidden");
    resetOpticalZoomPan();
  }

  async function loadSampleIntoOptical(sample) {
    setOpticalSourceMode("upload");
    const resp = await fetch(sample.sample_url);
    const blob = await resp.blob();
    const file = new File([blob], sample.filename, { type: blob.type || "image/jpeg" });
    await prepareOpticalImage(file, "upload");
  }

  // Browser WebRTC Camera Acquisition
  async function startCameraStream() {
    els.cameraErrorBox.classList.add("hidden");
    state.lastCameraErrorKeys = null;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showCameraError("optical.errApiTitle", "optical.errApiMsg");
      return;
    }

    els.btnCamStart.disabled = true;
    els.btnCamStart.textContent = t("optical.btnCamRequesting");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1280 },
          height: { ideal: 960 },
        },
        audio: false,
      });
      state.cameraStream = stream;
      els.cameraVideo.srcObject = stream;
      await els.cameraVideo.play();
      els.cameraVideo.classList.remove("hidden");
      els.cameraReticle.classList.remove("hidden");
      els.cameraPlaceholder.classList.add("hidden");
      els.btnCamCapture.disabled = false;
      els.btnCamStop.disabled = false;
      els.btnCamStart.textContent = t("optical.btnCamActive");
      setOptStatus("optical.statusLiveCamera");
    } catch (err) {
      let titleKey = "optical.errGenericTitle";
      let msgKey = "optical.errGenericMsg";
      if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
        titleKey = "optical.errDeniedTitle";
        msgKey = "optical.errDeniedMsg";
      } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
        titleKey = "optical.errNotFoundTitle";
        msgKey = "optical.errNotFoundMsg";
      } else if (err.name === "NotReadableError") {
        titleKey = "optical.errBusyTitle";
        msgKey = "optical.errBusyMsg";
      }
      showCameraError(titleKey, msgKey);
      els.btnCamStart.disabled = false;
      els.btnCamStart.textContent = t("optical.btnCamStart");
    }
  }

  function showCameraError(titleKey, msgKey) {
    state.lastCameraErrorKeys = { titleKey, msgKey };
    els.cameraErrorTitle.textContent = t(titleKey);
    els.cameraErrorMsg.textContent = t(msgKey);
    els.cameraErrorBox.classList.remove("hidden");
  }

  function stopCameraStream() {
    if (state.cameraStream) {
      state.cameraStream.getTracks().forEach((tr) => tr.stop());
      state.cameraStream = null;
    }
    els.cameraVideo.srcObject = null;
    els.cameraVideo.classList.add("hidden");
    els.cameraReticle.classList.add("hidden");
    els.cameraPlaceholder.classList.remove("hidden");
    els.btnCamStart.disabled = false;
    els.btnCamStart.textContent = t("optical.btnCamStart");
    els.btnCamCapture.disabled = true;
    els.btnCamStop.disabled = true;
    if (!state.optSession) setOptStatus("optical.statusReady");
  }

  function captureCameraFrame() {
    if (!state.cameraStream || !els.cameraVideo.videoWidth) return;
    const w = els.cameraVideo.videoWidth;
    const h = els.cameraVideo.videoHeight;
    els.cameraCanvas.width = w;
    els.cameraCanvas.height = h;
    const ctx = els.cameraCanvas.getContext("2d");
    ctx.drawImage(els.cameraVideo, 0, 0, w, h);

    els.cameraCanvas.toBlob(
      async (blob) => {
        if (!blob) return;
        const ts = Date.now();
        const file = new File([blob], `kalanchai_cam_${ts}.jpg`, { type: "image/jpeg" });
        const previewUrl = URL.createObjectURL(blob);
        const cap = { id: ts, file, previewUrl, timestamp: new Date().toLocaleTimeString() };
        state.cameraCaptures.unshift(cap);
        if (state.cameraCaptures.length > 8) {
          const old = state.cameraCaptures.pop();
          if (old) URL.revokeObjectURL(old.previewUrl);
        }
        state.activeCaptureId = cap.id;
        renderCaptureStrip();
        await prepareOpticalImage(file, "camera");
      },
      "image/jpeg",
      0.93
    );
  }

  function renderCaptureStrip() {
    if (state.cameraCaptures.length === 0) {
      els.captureStripWrap.classList.add("hidden");
      return;
    }
    els.captureStripWrap.classList.remove("hidden");
    els.captureStrip.innerHTML = "";
    state.cameraCaptures.forEach((cap) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `capture-thumb-btn ${cap.id === state.activeCaptureId ? "active" : ""}`;
      btn.title = t("optical.capturedAtTitle", { time: cap.timestamp });
      btn.innerHTML = `<img src="${cap.previewUrl}" alt="Captured frame" />`;
      btn.addEventListener("click", async () => {
        state.activeCaptureId = cap.id;
        renderCaptureStrip();
        await prepareOpticalImage(cap.file, "camera");
      });
      els.captureStrip.appendChild(btn);
    });
  }

  // -------------------------------------------------------------------------
  // OPTICAL MODULE — VIEWPORT (ORIGINAL / PREPROCESSED / BEFORE-AFTER / ZOOM / PAN)
  // -------------------------------------------------------------------------
  function applyOpticalTransform() {
    els.optDisplayImg.style.transform = `translate(${state.optPanX}px, ${state.optPanY}px) scale(${state.optZoom})`;
    els.zoomLabel.textContent = `${Math.round(state.optZoom * 100)}%`;
  }

  function resetOpticalZoomPan() {
    state.optZoom = 1.0;
    state.optPanX = 0;
    state.optPanY = 0;
    applyOpticalTransform();
  }

  function setOpticalViewMode(mode) {
    state.optViewMode = mode;
    [els.btnViewOriginal, els.btnViewProcessed, els.btnViewCompare].forEach((b) => {
      b.classList.toggle("active", b.dataset.vmode === mode);
    });
    if (!state.optSession) return;

    if (mode === "compare") {
      els.optPanStage.classList.add("hidden");
      els.optCompareStage.classList.remove("hidden");
      els.optCompareBefore.src = state.optSession.original_preview_data_url;
      els.optCompareAfter.src = state.optSession.processed_preview_data_url;
      updateCompareSlider(Number(els.compareSlider.value));
    } else {
      els.optCompareStage.classList.add("hidden");
      els.optPanStage.classList.remove("hidden");
      if (mode === "original") {
        els.optDisplayImg.src = state.optSession.original_preview_data_url;
        els.optModeBadge.textContent = t("optical.tagOriginal");
      } else {
        els.optDisplayImg.src = state.optSession.processed_preview_data_url;
        els.optModeBadge.textContent = t("optical.tagProcessed");
      }
      applyOpticalTransform();
    }
  }

  function updateCompareSlider(pct) {
    const clamped = Math.max(5, Math.min(95, pct));
    els.compareBeforeClip.style.clipPath = `inset(0 ${100 - clamped}% 0 0)`;
    els.compareDivider.style.left = `${clamped}%`;
  }

  function renderOpticalSession(data) {
    els.optViewportEmpty.classList.add("hidden");
    els.optTelemetry.classList.remove("hidden");

    const acq = data.acquisition;
    const prep = data.preprocessing;
    const q = data.quality;
    const srcLabel = acq.source_type === "camera" ? t("optical.sourceCamera") : t("optical.sourceUpload");
    els.optSessionMeta.textContent = t("optical.sessionMeta", {
      source: srcLabel,
      w: acq.width,
      h: acq.height,
      pw: prep.processed_dimensions[0],
      ph: prep.processed_dimensions[1],
      time: acq.captured_at,
    });

    setOpticalViewMode(state.optViewMode);

    // Quality Banner
    const statusClass =
      q.status === "suitable"
        ? "status-suitable"
        : q.status === "suitable_with_limitations"
          ? "status-limitations"
          : "status-insufficient";
    els.optQualityBanner.className = `quality-banner ${statusClass}`;
    els.optQualityLabel.textContent = I18N.translateQualityStatus(q.status, q.status_label);
    const cf = prep.color_fidelity || {};
    els.optQualitySummary.textContent = t("optical.qualityColorSummary", {
      delta: cf.delta_ab ?? 0,
      limit: cf.max_allowed_delta_ab ?? 9.0,
      state: cf.color_preserved ? t("optical.colorPreservedOk") : t("optical.colorGuardTriggered"),
    });
    els.optQualityScore.textContent = `${q.score_pct} / 100`;

    // Objective Optical Metrics Grid
    const m = q.metrics || {};
    const csLab = prep.color_space_summary && prep.color_space_summary.median_cielab_LabC;
    const csStr = csLab ? `L*${Math.round(csLab[0])} a*${Math.round(csLab[1])} b*${Math.round(csLab[2])}` : "—";
    els.optMetricsGrid.innerHTML = `
      <div class="opt-metric-tile"><span>${t("optical.metricResolution")}</span><strong>${m.width}&times;${m.height} px</strong></div>
      <div class="opt-metric-tile"><span>${t("optical.metricSharpness")}</span><strong>${m.sharpness_laplacian_var}</strong></div>
      <div class="opt-metric-tile"><span>${t("optical.metricLuminance")}</span><strong>${Math.round((m.mean_luminance || 0) * 100)}%</strong></div>
      <div class="opt-metric-tile"><span>${t("optical.metricUniformity")}</span><strong>${Math.round((m.illumination_uniformity || 0) * 100)}%</strong></div>
      <div class="opt-metric-tile"><span>${t("optical.metricReflections")}</span><strong>${m.reflection_hotspot_pct ?? 0}%</strong></div>
      <div class="opt-metric-tile"><span>${t("optical.metricNoise")}</span><strong>${m.noise_sigma}</strong></div>
      <div class="opt-metric-tile"><span>${t("optical.metricFlowerCoverage")}</span><strong>${m.flower_visible ? `${m.flower_coverage_pct}%` : t("optical.flowerNotIsolated")}</strong></div>
      <div class="opt-metric-tile"><span>${t("optical.metricDeltaAb")}</span><strong>${cf.delta_ab ?? 0}</strong></div>
      <div class="opt-metric-tile"><span>${t("optical.metricColorSpace")}</span><strong>${csStr}</strong></div>
    `;

    // Issues + Recommendations
    const sevMap = {
      high: t("optical.severityHigh"),
      medium: t("optical.severityMedium"),
      low: t("optical.severityLow"),
    };
    const rows = [];
    (q.issues || []).forEach((iss) => {
      const sevText = sevMap[iss.severity] || String(iss.severity || "").toUpperCase();
      const msg = I18N.translateQualityIssue(iss, m);
      rows.push(`<li><strong>[${sevText}]</strong> ${msg}</li>`);
    });
    const recs = I18N.translateQualityRecommendations(q.issues, q.recommendations);
    recs.forEach((rec) => {
      rows.push(`<li><em>${t("optical.recommendationPrefix")}</em> ${rec}</li>`);
    });
    els.optAdviceList.innerHTML = rows.join("");

    // Preprocessing Audit Log
    els.optOpsLog.innerHTML = (prep.operations_log || [])
      .map((op) => {
        const stepTitle = I18N.translatePreprocessStep(op.step);
        const appliedLbl = op.applied ? t("optical.opApplied") : t("optical.opSkipped");
        const detail = I18N.translatePreprocessDetail(op.detail);
        return `
        <div class="opt-op-row">
          <span><strong>${stepTitle}</strong></span>
          <span>${appliedLbl} &mdash; ${detail}</span>
        </div>`;
      })
      .join("");

    els.btnSendToAI.disabled = !(state.statusData && state.statusData.model_loaded);
  }

  // Forward Approved Optical Specimen -> KalanchAI Flower Analysis
  async function sendOpticalToAI() {
    if (!state.optSession) return;
    els.btnSendToAI.disabled = true;
    els.btnSendToAI.textContent = t("optical.btnSendingToAI");

    try {
      const fd = new FormData();
      fd.append("use_processed", els.chkSendProcessed.checked ? "true" : "false");
      const res = await fetch(`/api/optical/analyze/${state.optSession.session_id}`, {
        method: "POST",
        body: fd,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "AI analysis failed.");

      state.selectedFile = state.optActiveFile;
      const previewSrc =
        (data.optical_context && data.optical_context.processed_preview_data_url) ||
        state.optSession.processed_preview_data_url;
      els.previewImage.src = previewSrc;
      els.previewMeta.innerHTML =
        `<span>${t("analysis.viaOpticalMeta", { filename: data.filename })}</span>` +
        `<span>${data.image_dimensions.width} &times; ${data.image_dimensions.height} px</span>`;
      els.dropzoneEmpty.classList.add("hidden");
      els.previewStage.classList.remove("hidden");
      els.btnReset.classList.remove("hidden");

      renderResult(data);
      const srcKey =
        state.optSession.acquisition.source_type === "camera"
          ? "history.sourceOpticalCamera"
          : "history.sourceOpticalUpload";
      recordHistoryEntry(previewSrc, data, srcKey);
      switchTab("analysis");
    } catch (err) {
      alert(t("optical.errAnalyzePrefix", { msg: err.message }));
    } finally {
      els.btnSendToAI.textContent = t("optical.btnSendToAI");
      els.btnSendToAI.disabled = false;
    }
  }

  function setupOpticalEvents() {
    els.btnModeUpload.addEventListener("click", () => setOpticalSourceMode("upload"));
    els.btnModeCamera.addEventListener("click", () => setOpticalSourceMode("camera"));
    els.btnCameraFallbackUpload.addEventListener("click", () => setOpticalSourceMode("upload"));

    els.btnOptChooseFile.addEventListener("click", (e) => {
      e.stopPropagation();
      els.optFileInput.click();
    });
    els.btnOptReplace.addEventListener("click", (e) => {
      e.stopPropagation();
      els.optFileInput.click();
    });
    els.btnOptClear.addEventListener("click", (e) => {
      e.stopPropagation();
      clearOpticalSession();
    });
    els.optDropzone.addEventListener("click", () => {
      if (!state.optSession) els.optFileInput.click();
    });
    els.optFileInput.addEventListener("change", () => {
      if (els.optFileInput.files && els.optFileInput.files[0]) {
        prepareOpticalImage(els.optFileInput.files[0], "upload");
      }
    });

    ["dragenter", "dragover"].forEach((evt) => {
      els.optDropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        els.optDropzone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      els.optDropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        els.optDropzone.classList.remove("dragover");
      });
    });
    els.optDropzone.addEventListener("drop", (e) => {
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files[0]) prepareOpticalImage(files[0], "upload");
    });

    els.btnCamStart.addEventListener("click", startCameraStream);
    els.btnCamCapture.addEventListener("click", captureCameraFrame);
    els.btnCamStop.addEventListener("click", stopCameraStream);
    els.btnCamClearCaptures.addEventListener("click", () => {
      state.cameraCaptures.forEach((c) => URL.revokeObjectURL(c.previewUrl));
      state.cameraCaptures = [];
      state.activeCaptureId = null;
      renderCaptureStrip();
    });

    els.btnOptReprocess.addEventListener("click", reprocessOpticalSession);
    els.btnSendToAI.addEventListener("click", sendOpticalToAI);

    [els.btnViewOriginal, els.btnViewProcessed, els.btnViewCompare].forEach((b) => {
      b.addEventListener("click", () => setOpticalViewMode(b.dataset.vmode));
    });

    els.compareSlider.addEventListener("input", (e) => updateCompareSlider(Number(e.target.value)));

    els.btnZoomIn.addEventListener("click", () => {
      state.optZoom = Math.min(3.0, +(state.optZoom + 0.25).toFixed(2));
      applyOpticalTransform();
    });
    els.btnZoomOut.addEventListener("click", () => {
      state.optZoom = Math.max(0.5, +(state.optZoom - 0.25).toFixed(2));
      if (state.optZoom <= 1.0) {
        state.optPanX = 0;
        state.optPanY = 0;
      }
      applyOpticalTransform();
    });
    els.btnZoomFit.addEventListener("click", resetOpticalZoomPan);

    els.optPanStage.addEventListener("mousedown", (e) => {
      if (state.optZoom <= 1.0) return;
      state.optDragging = true;
      state.optDragStartX = e.clientX - state.optPanX;
      state.optDragStartY = e.clientY - state.optPanY;
      els.optPanStage.classList.add("dragging");
    });
    window.addEventListener("mousemove", (e) => {
      if (!state.optDragging) return;
      state.optPanX = e.clientX - state.optDragStartX;
      state.optPanY = e.clientY - state.optDragStartY;
      applyOpticalTransform();
    });
    window.addEventListener("mouseup", () => {
      if (!state.optDragging) return;
      state.optDragging = false;
      els.optPanStage.classList.remove("dragging");
    });
  }

  // -------------------------------------------------------------------------
  // DIRECT FLOWER ANALYSIS (UPLOAD + RESULT RENDERING + HISTORY)
  // -------------------------------------------------------------------------
  async function loadSampleForDirectAnalysis(sample) {
    const resp = await fetch(sample.sample_url);
    const blob = await resp.blob();
    const file = new File([blob], sample.filename, { type: blob.type || "image/jpeg" });
    setSelectedFile(file);
  }

  function setSelectedFile(file) {
    if (!file) return;
    if (state.selectedPreviewUrl) URL.revokeObjectURL(state.selectedPreviewUrl);
    state.selectedFile = file;
    state.selectedPreviewUrl = URL.createObjectURL(file);

    els.previewImage.src = state.selectedPreviewUrl;
    els.previewImage.onload = () => {
      els.previewMeta.innerHTML =
        `<span>${file.name}</span><span>${els.previewImage.naturalWidth} &times; ${els.previewImage.naturalHeight} px</span>`;
    };
    els.dropzoneEmpty.classList.add("hidden");
    els.previewStage.classList.remove("hidden");
    els.btnAnalyze.disabled = !(state.statusData && state.statusData.model_loaded);
    els.btnReset.classList.remove("hidden");
  }

  function resetSelection() {
    state.selectedFile = null;
    state.lastResult = null;
    els.fileInput.value = "";
    els.dropzoneEmpty.classList.remove("hidden");
    els.previewStage.classList.add("hidden");
    els.btnAnalyze.disabled = true;
    els.btnReset.classList.add("hidden");
    els.resultPlaceholder.classList.remove("hidden");
    els.resultContent.classList.add("hidden");
  }

  function setupDirectUploadEvents() {
    els.btnChooseFile.addEventListener("click", (e) => {
      e.stopPropagation();
      els.fileInput.click();
    });
    els.dropzone.addEventListener("click", () => els.fileInput.click());
    els.dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") els.fileInput.click();
    });
    els.fileInput.addEventListener("change", () => {
      if (els.fileInput.files && els.fileInput.files[0]) setSelectedFile(els.fileInput.files[0]);
    });

    ["dragenter", "dragover"].forEach((evt) => {
      els.dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        els.dropzone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      els.dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        els.dropzone.classList.remove("dragover");
      });
    });
    els.dropzone.addEventListener("drop", (e) => {
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files[0]) setSelectedFile(files[0]);
    });

    els.btnReset.addEventListener("click", resetSelection);
    els.btnAnalyze.addEventListener("click", runDirectAnalysis);

    if (els.btnSaveYolo) {
      els.btnSaveYolo.addEventListener("click", async () => {
        if (!state.selectedFile || !state.lastResult || !state.lastResult.flower_counting) return;
        const dets = state.lastResult.flower_counting.detections || [];
        if (dets.length === 0) return;
        els.btnSaveYolo.disabled = true;
        els.yoloSaveStatus.textContent = t("analysis.yoloSaving");
        try {
          const fd = new FormData();
          fd.append("file", state.selectedFile);
          fd.append("boxes_json", JSON.stringify(dets.map((d) => ({ class_id: d.class_id, bbox: d.bbox }))));
          fd.append("split", "train");
          const res = await fetch("/api/yolo/annotate", { method: "POST", body: fd });
          const out = await res.json();
          if (!res.ok) throw new Error(out.detail || "Failed to save annotation.");
          els.yoloSaveStatus.textContent = t("analysis.yoloSaved", { n: out.num_boxes, id: out.image_id });
        } catch (err) {
          els.yoloSaveStatus.textContent = t("analysis.yoloError", { msg: err.message });
        } finally {
          els.btnSaveYolo.disabled = false;
        }
      });
    }

    els.btnClearHistory.addEventListener("click", () => {
      state.history = [];
      renderHistory();
      els.dashHistoryVal.textContent = "0";
    });
  }

  async function runDirectAnalysis() {
    if (!state.selectedFile) return;

    els.btnAnalyze.disabled = true;
    els.scanOverlay.classList.remove("hidden");
    const steps = [
      t("analysis.scanStep1"),
      t("analysis.scanStep2"),
      t("analysis.scanStep3"),
      t("analysis.scanStep4"),
    ];
    let stepIdx = 0;
    els.scanStatusText.textContent = steps[0];
    const timer = setInterval(() => {
      stepIdx = Math.min(stepIdx + 1, steps.length - 1);
      els.scanStatusText.textContent = steps[stepIdx];
    }, 320);

    try {
      const formData = new FormData();
      formData.append("file", state.selectedFile);
      const response = await fetch("/api/predict", { method: "POST", body: formData });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Analysis failed.");

      await new Promise((r) => setTimeout(r, 320));
      renderResult(data);

      const thumbUrl = await fileToDataUrl(state.selectedFile);
      recordHistoryEntry(thumbUrl, data, "history.sourceDirectUpload");
    } catch (err) {
      alert(t("analysis.analyzeErrorPrefix", { msg: err.message }));
    } finally {
      clearInterval(timer);
      els.scanOverlay.classList.add("hidden");
      els.btnAnalyze.disabled = false;
    }
  }

  function fileToDataUrl(file) {
    return new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.readAsDataURL(file);
    });
  }

  function recordHistoryEntry(thumbUrl, result, sourceKey) {
    state.history.unshift({
      id: Date.now(),
      timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
      sourceKey,
      thumbUrl,
      result,
    });
    if (state.history.length > 20) state.history.pop();
    els.dashHistoryVal.textContent = String(state.history.length);
    renderHistory();
  }

  function renderResult(data) {
    state.lastResult = data;
    els.resultPlaceholder.classList.add("hidden");
    els.resultContent.classList.remove("hidden");

    const color = data.ui_color || { primary: "#64748B", soft_bg: "#F8FAFC", border: "#CBD5E1", text: "#334155" };

    // Reliability bar
    els.reliabilityBar.className = `reliability-bar ${data.is_reliable ? "is-reliable" : "is-uncertain"}`;
    els.reliabilityText.textContent = I18N.translateReliabilityLabel(data);
    els.latencyChip.textContent = data.model_meta ? `${data.model_meta.latency_ms} ms` : "";

    // Optical-to-AI Context Strip
    const octx = data.optical_context || null;
    if (octx && octx.original_preview_data_url && octx.processed_preview_data_url) {
      els.opticalContextStrip.classList.remove("hidden");
      const qStatus = octx.quality
        ? I18N.translateQualityStatus(octx.quality.status, octx.quality.status_label)
        : "";
      const dAb =
        octx.preprocessing && octx.preprocessing.color_fidelity
          ? octx.preprocessing.color_fidelity.delta_ab
          : 0;
      const srcShort = octx.source_type === "camera" ? t("optical.sourceCamera") : t("optical.sourceUpload");
      els.optCtxBadge.textContent = `${srcShort} · ${qStatus} · Δab=${dAb}`;
      els.ctxOrigImg.src = octx.original_preview_data_url;
      els.ctxProcImg.src = octx.processed_preview_data_url;
    } else {
      els.opticalContextStrip.classList.add("hidden");
    }

    // Hero panel
    const heroKey =
      data.arrangement_type === "mixed_colors"
        ? "mixed_colors"
        : data.status === "unsupported"
          ? "unsupported"
          : data.predicted_class_id || "uncertain";
    const dispLabel = I18N.translateDisplayLabel(heroKey, data.display_label);
    const beanCond = I18N.translateBeanCondition(heroKey, data.simulated_bean_condition);

    els.diagnosisHero.style.background = color.soft_bg;
    els.diagnosisHero.style.borderColor = color.primary;
    els.diagnosisHero.style.color = color.text;
    els.heroCondition.textContent = dispLabel;
    els.heroSubdetail.textContent = beanCond;

    els.confidenceBadge.style.borderColor = color.primary;
    els.confValue.style.color = color.primary;
    els.confValue.textContent = `${data.confidence_pct}%`;

    // Main vs Additional Flower Colors
    const cs = data.color_summary || null;
    const mainC = cs && cs.main_flower_color ? cs.main_flower_color : null;
    const addCs = (cs && cs.additional_flower_colors) || [];

    if (mainC) {
      const mainColorName = I18N.translateColor(mainC.class_id, mainC.flower_color_label);
      els.factMainColor.textContent = mainColorName.toUpperCase();
      els.factMainColor.style.color = mainC.ui_color.primary;
      els.factMainTile.style.borderColor = mainC.ui_color.primary;
      els.factMainTile.style.background = mainC.ui_color.soft_bg;
      els.factAdditionalColors.textContent =
        addCs.length > 0
          ? addCs.map((c) => `${I18N.translateColor(c.class_id, c.flower_color_label)} (${c.flower_count})`).join(", ")
          : t("analysis.none");
    } else {
      const fallbackColor = I18N.translateColor(heroKey, data.predicted_flower_color || "Uncertain");
      els.factMainColor.textContent = fallbackColor;
      els.factMainColor.style.color = color.primary;
      els.factMainTile.style.borderColor = color.border;
      els.factMainTile.style.background = color.soft_bg;
      els.factAdditionalColors.textContent = t("analysis.none");
    }
    els.factCondition.textContent = dispLabel;

    // Individual Flower Detection & Counting Panel
    const fc = data.flower_counting || null;
    if (fc && fc.total_flowers > 0 && fc.annotated_preview_data_url) {
      els.countingPanel.classList.remove("hidden");
      const total = fc.total_flowers;
      els.totalFlowersBadge.textContent =
        total === 1
          ? t("analysis.totalIdentifiedOne", { n: total })
          : t("analysis.totalIdentifiedMany", { n: total });
      els.annotatedFlowersImg.src = fc.annotated_preview_data_url;

      const mcLabel = mainC
        ? I18N.translateColor(mainC.class_id, mainC.flower_color_label).toUpperCase()
        : t("colors.uncertain").toUpperCase();
      const mcUi = mainC
        ? mainC.ui_color
        : { primary: "#64748B", soft_bg: "#F8FAFC", border: "#CBD5E1", text: "#334155" };
      const addLabel =
        addCs.length > 0
          ? addCs.map((c) => `${I18N.translateColor(c.class_id, c.flower_color_label)} (${c.flower_count})`).join(" · ")
          : t("analysis.none");
      const uncCnt = (cs && (cs.uncertain_or_obscured_count ?? cs.uncertain_flower_count)) || 0;
      const uncSuffix = uncCnt > 0 ? t("analysis.bannerUncertain", { n: uncCnt }) : "";
      const overallPct =
        cs && typeof cs.overall_analysis_confidence_pct === "number" && cs.overall_analysis_confidence_pct > 0
          ? t("analysis.bannerOverall", { pct: cs.overall_analysis_confidence_pct.toFixed(1) })
          : "";
      els.colorSummaryBanner.innerHTML = `
        <span class="summary-pill-main" style="background:${mcUi.soft_bg}; border-color:${mcUi.primary}; color:${mcUi.text}">
          <span class="legend-swatch" style="background:${mcUi.primary}"></span>
          ${t("analysis.bannerMainColor", { color: mcLabel })}
        </span>
        <span class="summary-pill-add">${t("analysis.bannerAdditional", {
          colors: addLabel,
          overall: overallPct,
          uncertain: uncSuffix,
        })}</span>
      `;

      const legendMap = {};
      ((state.statusData && state.statusData.legend) || []).forEach((it) => {
        legendMap[it.class_id] = it;
      });
      legendMap["uncertain"] = {
        flower_color_label: "Uncertain",
        ui_color: { primary: "#64748B", soft_bg: "#F8FAFC", border: "#CBD5E1", text: "#334155" },
      };

      const order = ["white", "pink_magenta", "yellow", "orange", "red"];
      if (fc.counts_by_category && fc.counts_by_category.uncertain > 0) order.push("uncertain");
      els.countsGrid.innerHTML = "";
      order.forEach((cid) => {
        const cnt = (fc.counts_by_category && fc.counts_by_category[cid]) || 0;
        const meta = legendMap[cid] || {
          flower_color_label: cid,
          ui_color: { primary: "#64748B", soft_bg: "#F8FAFC", border: "#CBD5E1", text: "#334155" },
        };
        const uc = meta.ui_color;
        const tile = document.createElement("div");
        tile.className = `count-card ${cnt === 0 ? "zero-count" : ""}`;
        tile.style.background = cnt > 0 ? uc.soft_bg : "#ffffff";
        tile.style.borderColor = cnt > 0 ? uc.primary : "#e2e8f0";
        tile.style.color = uc.text;
        tile.innerHTML = `
          <span class="count-num" style="color:${cnt > 0 ? uc.primary : "#94a3b8"}">${cnt}</span>
          <span class="count-name">${I18N.translateColor(cid, meta.flower_color_label)}</span>
          <span class="count-unit">${cnt === 1 ? t("analysis.flowerUnitOne") : t("analysis.flowerUnitMany")}</span>
        `;
        els.countsGrid.appendChild(tile);
      });

      const dets = fc.detections || [];
      if (dets.length > 0) {
        els.detectionsListWrap.classList.remove("hidden");
        els.detectionsChips.innerHTML = "";
        dets.forEach((d) => {
          const uc = d.ui_color;
          const chip = document.createElement("span");
          chip.className = "det-chip";
          chip.style.background = uc.soft_bg;
          chip.style.borderColor = uc.border;
          chip.style.color = uc.text;
          const cName = I18N.translateColor(d.class_id, d.flower_color_label);
          const dLbl = I18N.translateDisplayLabel(d.class_id, d.display_label);
          const confPart = d.class_id === "uncertain" ? t("colors.uncertain") : `${d.confidence_pct}%`;
          chip.innerHTML =
            `<span class="legend-swatch" style="background:${uc.primary}"></span>` +
            `#${d.flower_id} ${cName} (${dLbl}) &middot; ${confPart}`;
          els.detectionsChips.appendChild(chip);
        });
      } else {
        els.detectionsListWrap.classList.add("hidden");
      }
    } else {
      els.countingPanel.classList.add("hidden");
    }

    // Multi-Flower Category Cards
    const detectedCats = data.detected_categories || [];
    if (detectedCats.length > 0) {
      els.multiDetectSection.classList.remove("hidden");
      els.multiDetectTitle.textContent =
        detectedCats.length > 1
          ? t("analysis.multiTitleMany", { n: detectedCats.length })
          : t("analysis.multiTitleSingle");
      els.multiDetectGrid.innerHTML = "";
      detectedCats.forEach((cat) => {
        const cc = cat.ui_color;
        const card = document.createElement("div");
        card.className = "detect-card";
        card.style.background = cc.soft_bg;
        card.style.borderColor = cc.primary;
        card.style.color = cc.text;
        const catColor = I18N.translateColor(cat.class_id, cat.flower_color_label);
        const catDisp = I18N.translateDisplayLabel(cat.class_id, cat.display_label);
        const catCond = I18N.translateBeanCondition(cat.class_id, cat.simulated_bean_condition);
        card.innerHTML = `
          <div class="detect-card-top">
            <span class="detect-card-color">${t("analysis.detectedFlowersCard", { color: catColor })}</span>
            <span class="detect-card-conf" style="color:${cc.primary}; border-color:${cc.border}">
              ${cat.confidence_pct}%
            </span>
          </div>
          <div class="detect-card-state">${t("analysis.simulatedBeanStateLine", { label: catDisp })}</div>
          <div class="detect-card-sub">${catCond}</div>
        `;
        els.multiDetectGrid.appendChild(card);
      });
    } else {
      els.multiDetectSection.classList.add("hidden");
    }

    // Uncertainty notice
    if (data.uncertainty_reasons && data.uncertainty_reasons.length > 0) {
      els.uncertaintyBox.classList.remove("hidden");
      els.uncertaintyList.innerHTML = data.uncertainty_reasons
        .map((r) => `<li>${I18N.translateUncertaintyReason(r)}</li>`)
        .join("");
    } else {
      els.uncertaintyBox.classList.add("hidden");
    }

    els.resultExplanation.textContent = I18N.translateExplanation(data);

    // Isolated ROI preview
    const seg = data.segmentation || null;
    if (seg && seg.overlay_preview_data_url) {
      els.roiPanel.classList.remove("hidden");
      els.roiOverlayImg.src = seg.overlay_preview_data_url;
      if (seg.flower_detected && seg.isolated_preview_data_url) {
        els.roiIsolatedWrap.classList.remove("hidden");
        els.roiIsolatedImg.src = seg.isolated_preview_data_url;
        const suppressedPct = Math.round((seg.background_suppressed_ratio || 0) * 100);
        const flowerPct = Math.round((seg.flower_area_ratio || 0) * 100);
        els.roiStatsChip.textContent = t("analysis.roiStats", { flower: flowerPct, bg: suppressedPct });
      } else {
        els.roiIsolatedWrap.classList.add("hidden");
        els.roiStatsChip.textContent = t("analysis.roiNone");
      }
    } else {
      els.roiPanel.classList.add("hidden");
    }

    // Probability bars
    const isMulti = data.task_type === "multilabel";
    els.probSectionTitle.textContent = isMulti ? t("analysis.probTitleMulti") : t("analysis.probTitleSingle");
    els.probBars.innerHTML = "";
    (data.probabilities || []).forEach((item) => {
      const row = document.createElement("div");
      row.className = "prob-row";
      const detectedBadge = item.detected
        ? `<span class="prob-tag" style="background:${item.ui_color.primary}; color:#ffffff">${t("analysis.probDetectedTag")}</span>`
        : "";
      const threshMark =
        isMulti && item.threshold_pct
          ? `<span class="prob-thresh-mark" style="left:${Math.min(98, Math.max(2, item.threshold_pct))}%" title="${t("analysis.probThreshTitle", { pct: item.threshold_pct })}"></span>`
          : "";
      const cLbl = I18N.translateColor(item.class_id, item.flower_color_label);
      const dLbl = I18N.translateDisplayLabel(item.class_id, item.display_label);
      row.innerHTML = `
        <div class="prob-row-head">
          <div class="prob-cat-left">
            <span class="legend-swatch" style="background:${item.ui_color.primary}"></span>
            <span>${cLbl}</span>
            <span class="prob-tag" style="background:${item.ui_color.soft_bg}; color:${item.ui_color.text}; border:1px solid ${item.ui_color.border}">
              ${dLbl}
            </span>
            ${detectedBadge}
          </div>
          <strong>${item.percentage.toFixed(1)}%</strong>
        </div>
        <div class="prob-track">
          <div class="prob-fill" style="width:${Math.max(item.percentage, 0.5)}%; background:${item.ui_color.primary}"></div>
          ${threshMark}
        </div>
      `;
      els.probBars.appendChild(row);
    });

    const simStr =
      data.ood_cosine_similarity !== null
        ? `${data.ood_cosine_similarity} ${t("analysis.techOodMin", { val: data.ood_threshold })}`
        : "N/A";
    els.techGrid.innerHTML = `
      <div class="tech-item"><strong>${t("analysis.techOod")}</strong> ${simStr}</div>
      <div class="tech-item"><strong>${t("analysis.techEntropy")}</strong> ${data.normalized_entropy}</div>
      <div class="tech-item"><strong>${t("analysis.techResolution")}</strong> ${data.image_dimensions.width}&times;${data.image_dimensions.height}</div>
      <div class="tech-item"><strong>${t("analysis.techDevice")}</strong> ${data.model_meta.device}</div>
    `;
  }

  function renderHistory() {
    if (state.history.length === 0) {
      els.historyEmpty.classList.remove("hidden");
      els.historyStrip.classList.add("hidden");
      return;
    }
    els.historyEmpty.classList.add("hidden");
    els.historyStrip.classList.remove("hidden");
    els.historyStrip.innerHTML = "";

    state.history.forEach((entry) => {
      const r = entry.result;
      const c = r.ui_color;
      const card = document.createElement("div");
      card.className = "history-item";
      const totalF = (r.flower_counting && r.flower_counting.total_flowers) || 0;
      const heroKey =
        r.arrangement_type === "mixed_colors"
          ? "mixed_colors"
          : r.status === "unsupported"
            ? "unsupported"
            : r.predicted_class_id || "uncertain";
      const dispLbl = I18N.translateDisplayLabel(heroKey, r.display_label);
      const colorLbl = I18N.translateColor(heroKey, r.predicted_flower_color);
      const unit = totalF === 1 ? t("analysis.flowerUnitOne") : t("analysis.flowerUnitMany");
      card.innerHTML = `
        <img class="history-thumb" src="${entry.thumbUrl}" alt="${r.filename}" />
        <div class="history-info">
          <span class="history-badge" style="background:${c.soft_bg}; color:${c.text}; border:1px solid ${c.border}">
            ${dispLbl} &middot; ${r.confidence_pct}%
          </span>
          <div class="history-sub">${colorLbl} (${totalF} ${unit})</div>
          <div class="history-sub">${t(entry.sourceKey)} &middot; ${entry.timestamp} &middot; ${r.filename}</div>
        </div>
      `;
      card.addEventListener("click", () => {
        els.previewImage.src = entry.thumbUrl;
        els.dropzoneEmpty.classList.add("hidden");
        els.previewStage.classList.remove("hidden");
        els.btnReset.classList.remove("hidden");
        renderResult(r);
        switchTab("analysis");
      });
      els.historyStrip.appendChild(card);
    });
  }

  // -------------------------------------------------------------------------
  // MODEL PERFORMANCE & SCIENTIFIC METRICS
  // -------------------------------------------------------------------------
  function renderScientificMetrics(evalSummary) {
    if (!evalSummary) {
      els.scienceMetricsContainer.innerHTML = `<p class="helper-copy">${t("performance.noEvalHtml")}</p>`;
      return;
    }
    const sr = evalSummary.split_report || {};
    const testEval = (evalSummary.evaluation && evalSummary.evaluation.test) || null;
    const valEval = (evalSummary.evaluation && evalSummary.evaluation.val) || null;
    const activeEval = testEval || valEval;
    const activeSplitName = testEval ? t("performance.splitTest") : t("performance.splitVal");

    const augSummary = (state.statusData && state.statusData.augmentation_summary) || null;
    const augTotal =
      (augSummary && augSummary.augmented_images_generated_total) || sr.augmented_train_added || 0;
    const origTotal = sr.total_images || 0;
    const combinedTotal = origTotal + augTotal;
    const trainOrig = (sr.split_totals && sr.split_totals.train) || 0;
    const valOrig = (sr.split_totals && sr.split_totals.val) || 0;
    const testOrig = (sr.split_totals && sr.split_totals.test) || 0;
    const trainCombined = trainOrig + augTotal;

    const augPerCls = (augSummary && augSummary.augmented_train_per_class) || {};
    const combTrainPerCls = (augSummary && augSummary.combined_train_per_class) || {};

    const classRows = Object.entries(sr.total_per_class || {})
      .map(([c, n]) => {
        const aCnt = augPerCls[c] || 0;
        const cTrain = combTrainPerCls[c] || 0;
        const augPart =
          aCnt > 0 ? t("performance.perClassAugPart", { aug: aCnt, trainTotal: cTrain }) : "";
        return `<li>${t("performance.perClassItem", {
          color: `<strong>${I18N.translateColor(c, c)}</strong> (<code>${c}</code>)`,
          orig: n,
          augPart,
        })}</li>`;
      })
      .join("");

    const qcGridHtml =
      state.statusData && state.statusData.has_augmentation_qc_grid
        ? `<div style="margin-top:12px">
             <div class="section-mini-title">${t("performance.qcGridTitle")}</div>
             <div class="annotated-box-wrap" style="background:#ffffff; padding:6px">
               <img src="/api/augmentation-qc-grid?v=8" alt="Original vs augmented samples grid" style="max-height:420px; width:100%; object-fit:contain" />
             </div>
           </div>`
        : "";

    const limitRows = (evalSummary.limitations || [])
      .map((l) => `<li>${I18N.translateLimitation(l)}</li>`)
      .join("");

    const isMulti = evalSummary.task_type === "multilabel";
    const m1Label = `${activeSplitName} Macro-F1`;
    const m1Val = activeEval ? ((isMulti ? activeEval.macro_f1 : activeEval.accuracy) * 100).toFixed(1) + "%" : "N/A";
    const m2Label = `${activeSplitName} mAP / Micro-F1`;
    const m2Val = activeEval
      ? isMulti
        ? `${(activeEval.mAP * 100).toFixed(1)}% / ${(activeEval.micro_f1 * 100).toFixed(1)}%`
        : (activeEval.macro_f1 * 100).toFixed(1) + "%"
      : "N/A";

    const yoloStat = (state.statusData && state.statusData.yolo_annotations) || null;
    const yoloHtml = yoloStat
      ? `<div class="disclaimer-callout" style="margin-top:8px">
           <strong>${t("performance.yoloReadyTitle")}</strong>
           ${t("performance.yoloReadyBody", {
             imgs: `<code>${yoloStat.annotated_images_total ?? 0}</code>`,
             boxes: `<code>${yoloStat.annotated_boxes_total ?? 0}</code>`,
             target: yoloStat.recommended_minimum_annotated_images ?? 50,
           })}
         </div>`
      : "";

    const augTileValue =
      augTotal > 0
        ? t("performance.tileAugVal", { aug: augTotal, trainTotal: trainCombined, combined: combinedTotal })
        : t("performance.tileAugNone");

    els.scienceMetricsContainer.innerHTML = `
      <div class="metric-kv-grid">
        <div class="fact-tile">
          <span class="fact-label">${t("performance.tileOriginals")}</span>
          <strong class="fact-value">${t("performance.tileOriginalsVal", {
            total: origTotal,
            train: trainOrig,
            val: valOrig,
            test: testOrig,
          })}</strong>
        </div>
        <div class="fact-tile" style="border-color:#0f766e; background:#f0fdfa">
          <span class="fact-label">${t("performance.tileAug")}</span>
          <strong class="fact-value" style="color:#0f766e">${augTileValue}</strong>
        </div>
        <div class="fact-tile">
          <span class="fact-label">${t("performance.tileArch")}</span>
          <strong class="fact-value">${
            evalSummary.arch === "color_aware_mobilenet_v3_small"
              ? t("performance.tileArchColorAware")
              : t("performance.tileArchMulti")
          }</strong>
        </div>
        <div class="fact-tile">
          <span class="fact-label">${m1Label} / ${m2Label}</span>
          <strong class="fact-value">${m1Val} &middot; ${m2Val}</strong>
        </div>
      </div>
      ${yoloHtml}
      <div>
        <div class="section-mini-title">${t("performance.perClassTitle")}</div>
        <ul class="science-list">${classRows}</ul>
      </div>
      ${qcGridHtml}
      <div>
        <div class="section-mini-title">${t("performance.limitationsTitle")}</div>
        <ul class="science-list">${limitRows}</ul>
      </div>
    `;
  }

  // -------------------------------------------------------------------------
  // DATASET STAGING & REVIEW QUEUE
  // -------------------------------------------------------------------------
  function setupStagingForm() {
    els.stageForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const fileInput = document.getElementById("stageFile");
      if (!fileInput.files || !fileInput.files[0]) return;

      const checked = Array.from(document.querySelectorAll('input[name="stageLabels"]:checked')).map((el) => el.value);
      if (checked.length === 0) {
        els.stageFeedback.className = "form-feedback err";
        els.stageFeedback.textContent = t("dataset.errNoLabel");
        els.stageFeedback.classList.remove("hidden");
        return;
      }

      const fd = new FormData();
      fd.append("file", fileInput.files[0]);
      fd.append("proposed_label", checked.join("|"));
      fd.append("author", document.getElementById("stageAuthor").value);
      fd.append("source_note", document.getElementById("stageSource").value);
      fd.append("license_name", document.getElementById("stageLicense").value);

      els.stageFeedback.classList.add("hidden");
      try {
        const res = await fetch("/api/staging/submit", { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Staging failed.");
        els.stageFeedback.className = "form-feedback ok";
        els.stageFeedback.textContent = t("dataset.stagedSuccess", {
          id: data.item_id,
          label: data.proposed_label,
        });
        els.stageFeedback.classList.remove("hidden");
        els.stageForm.reset();
        if (els.stageLicense) els.stageLicense.value = t("dataset.defaultLicense");
        loadStagingQueue();
      } catch (err) {
        els.stageFeedback.className = "form-feedback err";
        els.stageFeedback.textContent = err.message;
        els.stageFeedback.classList.remove("hidden");
      }
    });

    els.btnRefreshStaging.addEventListener("click", loadStagingQueue);
  }

  function renderStagingList(items) {
    if (!items || items.length === 0) {
      els.stagingList.innerHTML = `<div class="history-empty">${t("dataset.queueEmpty")}</div>`;
      return;
    }
    els.stagingList.innerHTML = "";
    items.forEach((item) => {
      const row = document.createElement("div");
      row.className = "staging-item";
      const isPending = item.status === "pending_review";
      row.innerHTML = `
        <div>
          <strong>${item.item_id}</strong> &middot; <code>${item.proposed_label}</code>
          <div class="history-sub">${item.original_filename} &middot; ${t("dataset.statusLabel")} <strong>${I18N.translateStagingStatus(item.status)}</strong></div>
        </div>
        ${
          isPending
            ? `<div class="staging-actions">
                <button type="button" class="btn-primary btn-sm" data-approve="${item.item_id}">${t("dataset.btnApprove")}</button>
                <button type="button" class="btn-secondary btn-sm" data-reject="${item.item_id}">${t("dataset.btnReject")}</button>
              </div>`
            : ""
        }
      `;
      if (isPending) {
        row.querySelector(`[data-approve="${item.item_id}"]`).addEventListener("click", async () => {
          await fetch(`/api/staging/${item.item_id}/approve`, { method: "POST" });
          loadStagingQueue();
        });
        row.querySelector(`[data-reject="${item.item_id}"]`).addEventListener("click", async () => {
          await fetch(`/api/staging/${item.item_id}/reject`, { method: "POST" });
          loadStagingQueue();
        });
      }
      els.stagingList.appendChild(row);
    });
  }

  async function loadStagingQueue() {
    try {
      const res = await fetch("/api/staging");
      const data = await res.json();
      state.stagingItems = data.items || [];
      renderStagingList(state.stagingItems);
    } catch {
      els.stagingList.innerHTML = `<div class="history-empty">${t("dataset.queueError")}</div>`;
    }
  }

  // -------------------------------------------------------------------------
  // OPTICAL CALIBRATION CONTROLS & HISTORY
  // -------------------------------------------------------------------------
  async function loadCalibrationState() {
    try {
      const res = await fetch("/api/optical/calibration");
      if (!res.ok) return;
      const data = await res.json();
      state.calProfile = data.active_profile;
      state.calHistory = data.history || [];
      renderCalibrationState(state.calProfile, state.calHistory);
    } catch {
      // Non-fatal
    }
  }

  function renderCalibrationState(profile, history) {
    if (!profile || !els.calStatusPill) return;
    const st = profile.overall_status || "uncalibrated";
    els.calStatusPill.className =
      st === "calibrated"
        ? "cal-status-pill cal-calibrated"
        : st === "partially_calibrated"
          ? "cal-status-pill cal-partial"
          : "cal-status-pill cal-uncalibrated";
    els.calStatusPill.textContent =
      st === "calibrated"
        ? t("optical.calStatusCalibrated")
        : st === "partially_calibrated"
          ? t("optical.calStatusPartial")
          : t("optical.calStatusUncalibrated");

    const wb = profile.white_balance_color || {};
    const ill = profile.illumination || {};
    const cam = profile.camera_intrinsics || {};
    els.calSummaryGrid.innerHTML = `
      <div class="opt-metric-tile"><span>WB / Color</span><strong>${wb.calibrated ? (wb.method || "OK") : "—"}</strong></div>
      <div class="opt-metric-tile"><span>${t("optical.metricUniformity")}</span><strong>${ill.calibrated ? `${Math.round((ill.uniformity_score || 0) * 100)}%` : "—"}</strong></div>
      <div class="opt-metric-tile"><span>Lens k1</span><strong>${cam.calibrated ? (cam.radial_distortion && cam.radial_distortion.k1) : "—"}</strong></div>
    `;

    if (!history || history.length === 0) {
      els.calHistoryList.innerHTML = `<div class="cal-hist-item">${t("optical.calHistoryEmpty")}</div>`;
    } else {
      els.calHistoryList.innerHTML = history
        .slice(0, 6)
        .map(
          (h) =>
            `<div class="cal-hist-item"><strong>${h.stage}</strong> (${h.validated ? "OK" : "FAIL"}) &middot; ${h.timestamp}<br/>${h.summary}</div>`
        )
        .join("");
    }
  }

  function setupCalibrationEvents() {
    if (!els.calFileInput) return;
    const trigger = (action) => {
      state.pendingCalAction = action;
      els.calFileInput.value = "";
      els.calFileInput.click();
    };
    if (els.btnCalWbCard) els.btnCalWbCard.addEventListener("click", () => trigger("wb_card"));
    if (els.btnCalColorChart) els.btnCalColorChart.addEventListener("click", () => trigger("color_chart"));
    if (els.btnCalIllum) els.btnCalIllum.addEventListener("click", () => trigger("illumination"));
    if (els.btnCalCamera) els.btnCalCamera.addEventListener("click", () => trigger("camera"));

    if (els.btnCalReset) {
      els.btnCalReset.addEventListener("click", async () => {
        const res = await fetch("/api/optical/calibration/reset", { method: "POST" });
        if (res.ok) {
          const data = await res.json();
          state.calProfile = data.active_profile;
          state.calHistory = data.history || [];
          renderCalibrationState(state.calProfile, state.calHistory);
          els.calFeedback.textContent = `${t("optical.calDonePrefix")} ${t("optical.calStatusUncalibrated")}`;
          els.calFeedback.classList.remove("hidden");
        }
      });
    }

    els.calFileInput.addEventListener("change", async () => {
      const file = els.calFileInput.files && els.calFileInput.files[0];
      if (!file || !state.pendingCalAction) return;
      els.calFeedback.textContent = t("optical.calWorking");
      els.calFeedback.classList.remove("hidden");

      const fd = new FormData();
      fd.append("file", file);
      let url = "/api/optical/calibration/white-balance";
      if (state.pendingCalAction === "wb_card") {
        fd.append("mode", "neutral_card");
      } else if (state.pendingCalAction === "color_chart") {
        fd.append("mode", "color_chart");
      } else if (state.pendingCalAction === "illumination") {
        url = "/api/optical/calibration/illumination";
      } else if (state.pendingCalAction === "camera") {
        url = "/api/optical/calibration/camera";
      }

      try {
        const res = await fetch(url, { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Calibration failed.");
        state.calProfile = data.active_profile;
        state.calHistory = data.history || [];
        renderCalibrationState(state.calProfile, state.calHistory);
        const lastMsg = (state.calHistory[0] && state.calHistory[0].summary) || "OK";
        els.calFeedback.textContent = `${t("optical.calDonePrefix")} ${lastMsg}`;
      } catch (err) {
        els.calFeedback.textContent = `${t("optical.calDonePrefix")} ${err.message}`;
      }
    });
  }

  // Bootstrap KalanchAI with centralized i18n (`pt-BR` default)
  I18N.init();
  I18N.onChange(() => refreshDynamicTranslations());
  if (els.stageLicense) els.stageLicense.value = t("dataset.defaultLicense");

  setupNavigation();
  setupOpticalEvents();
  setupCalibrationEvents();
  setupDirectUploadEvents();
  setupStagingForm();
  loadStatus();
  loadCalibrationState();
})();
