/**
 * KalanchAI Centralized Internationalization (i18n) Engine.
 * Supports Brazilian Portuguese (`pt-BR`, default) and English (`en-US`)
 * with localStorage persistence and zero-reload live UI updates.
 */
(() => {
  const DEFAULT_LANG = "pt-BR";
  const SUPPORTED = ["pt-BR", "en-US"];
  const STORAGE_KEY = "kalanchai_language";

  let currentLang = DEFAULT_LANG;
  const listeners = [];

  function readStoredLang() {
    try {
      const saved = window.localStorage.getItem(STORAGE_KEY);
      if (saved && SUPPORTED.includes(saved)) return saved;
    } catch {
      // Ignore storage access errors in restricted privacy contexts
    }
    return DEFAULT_LANG;
  }

  function writeStoredLang(lang) {
    try {
      window.localStorage.setItem(STORAGE_KEY, lang);
    } catch {
      // Ignore storage write errors
    }
  }

  function resolveKey(dict, path) {
    if (!dict || !path) return undefined;
    const parts = path.split(".");
    let cur = dict;
    for (const part of parts) {
      if (cur && typeof cur === "object" && Object.prototype.hasOwnProperty.call(cur, part)) {
        cur = cur[part];
      } else {
        return undefined;
      }
    }
    return typeof cur === "string" ? cur : undefined;
  }

  function interpolate(template, params) {
    if (!params) return template;
    return template.replace(/\{(\w+)\}/g, (_, key) =>
      Object.prototype.hasOwnProperty.call(params, key) ? String(params[key]) : `{${key}}`
    );
  }

  function t(key, params) {
    const bundles = window.KALANCHAI_I18N_MESSAGES || {};
    const primary = resolveKey(bundles[currentLang], key);
    if (primary !== undefined) return interpolate(primary, params);
    const fallback = resolveKey(bundles["en-US"], key);
    if (fallback !== undefined) return interpolate(fallback, params);
    return key;
  }

  function applyTranslations(root = document) {
    document.documentElement.lang = currentLang;
    document.title = t("meta.pageTitle");

    root.querySelectorAll("[data-i18n]").forEach((el) => {
      el.textContent = t(el.dataset.i18n);
    });
    root.querySelectorAll("[data-i18n-html]").forEach((el) => {
      el.innerHTML = t(el.dataset.i18nHtml);
    });
    root.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
      el.setAttribute("placeholder", t(el.dataset.i18nPlaceholder));
    });
    root.querySelectorAll("[data-i18n-title]").forEach((el) => {
      el.setAttribute("title", t(el.dataset.i18nTitle));
    });
    root.querySelectorAll("[data-i18n-aria]").forEach((el) => {
      el.setAttribute("aria-label", t(el.dataset.i18nAria));
    });

    const btn = document.getElementById("btnLangSwitch");
    if (btn) {
      btn.textContent = t("meta.langButtonLabel");
      btn.title = t("meta.langButtonTitle");
      btn.setAttribute("aria-label", t("meta.langButtonTitle"));
    }
  }

  function setLanguage(lang) {
    const next = SUPPORTED.includes(lang) ? lang : DEFAULT_LANG;
    currentLang = next;
    writeStoredLang(next);
    applyTranslations(document);
    listeners.forEach((cb) => {
      try {
        cb(currentLang);
      } catch {
        // Keep listeners isolated
      }
    });
  }

  function toggleLanguage() {
    setLanguage(currentLang === "pt-BR" ? "en-US" : "pt-BR");
  }

  function init() {
    currentLang = readStoredLang();
    applyTranslations(document);
    return currentLang;
  }

  function onChange(cb) {
    if (typeof cb === "function") listeners.push(cb);
  }

  // -------------------------------------------------------------------------
  // Domain-Aware Translators (keep backend API JSON cleanly English while
  // translating all user-facing values faithfully in the active UI language)
  // -------------------------------------------------------------------------
  function translateColor(classId, fallback) {
    const key = `colors.${classId}`;
    const val = t(key);
    return val !== key ? val : fallback || classId;
  }

  function translateDisplayLabel(classId, fallback) {
    const key = `displayLabels.${classId}`;
    const val = t(key);
    if (val !== key) return val;
    if (!fallback) return "";
    const low = String(fallback).toLowerCase();
    if (low === "healthy") return t("displayLabels.pink_magenta");
    if (low === "early stress") return t("displayLabels.yellow");
    if (low === "moderate stress") return t("displayLabels.orange");
    if (low === "severe stress") return t("displayLabels.red");
    if (low === "mixed colors") return t("displayLabels.mixed_colors");
    if (low === "uncertain") return t("displayLabels.uncertain");
    return fallback;
  }

  function translateBeanCondition(classId, fallback) {
    const key = `beanConditions.${classId}`;
    const val = t(key);
    return val !== key ? val : fallback || "";
  }

  function translateQualityStatus(statusCode, fallback) {
    const key = `qualityStatus.${statusCode}`;
    const val = t(key);
    return val !== key ? val : fallback || statusCode;
  }

  function translateQualityIssue(issue, metrics) {
    const code = issue && issue.code;
    const m = metrics || {};
    if (!code) return issue && issue.message ? issue.message : "";
    const key = `qualityIssues.${code}`;
    if (resolveKey((window.KALANCHAI_I18N_MESSAGES || {})[currentLang], key) === undefined) {
      return issue.message || code;
    }
    const valMap = {
      very_low_resolution: { w: m.width || 0, h: m.height || 0 },
      low_resolution: { w: m.width || 0, h: m.height || 0 },
      excessive_blur: { val: m.sharpness_laplacian_var ?? 0 },
      mild_blur: { val: m.sharpness_laplacian_var ?? 0 },
      underexposure: { val: m.mean_luminance ?? 0 },
      dim_lighting: { val: m.mean_luminance ?? 0 },
      overexposure: { val: Math.round(m.overexposed_pct ?? 0) },
      bright_highlights: { val: Math.round(m.overexposed_pct ?? 0) },
      uneven_illumination: { val: m.illumination_uniformity ?? 0 },
      excessive_reflections: { val: m.reflection_hotspot_pct ?? 0 },
      excessive_noise: { val: m.noise_sigma ?? 0 },
      color_cast: { val: m.color_cast_index ?? 0 },
      incomplete_flower_visibility: {},
      small_flower_area: { val: m.flower_coverage_pct ?? 0 },
    };
    return t(key, valMap[code] || {});
  }

  function translateQualityRecommendations(issues, rawRecs) {
    if (!issues || issues.length === 0) {
      return [t("qualityRecommendations.ready")];
    }
    const translated = [];
    issues.forEach((iss) => {
      const k = `qualityRecommendations.${iss.code}`;
      const val = t(k);
      if (val !== k) translated.push(val);
    });
    return translated.length > 0 ? translated : rawRecs || [];
  }

  function translatePreprocessStep(stepName) {
    const k = `preprocessSteps.${stepName}`;
    const val = t(k);
    return val !== k ? val : stepName;
  }

  function translatePreprocessDetail(detail) {
    if (currentLang === "en-US" || !detail) return detail || "";
    return String(detail)
      .replace("Preserved native", "Dimensão nativa preservada")
      .replace("Neutral-region gains", "Ganhos em regiões neutras")
      .replace("Neutral balance already within tolerance", "Balanço neutro já dentro da tolerância")
      .replace(
        "Skipped (no neutral reference surface — protecting true flower color)",
        "Ignorado (sem superfície neutra de referência — protegendo a cor real da flor)"
      )
      .replace("Exposure balanced", "Exposição equilibrada")
      .replace("Clean sensor signal", "Sinal de sensor limpo")
      .replace("Detected noise", "Ruído detectado")
      .replace("gentle edge-preserving blend", "suavização leve preservando bordas")
      .replace("Contrast already healthy", "Contraste já adequado")
      .replace("Low contrast", "Contraste baixo")
      .replace("contrast", "contraste")
      .replace(
        "Reverted color/lighting adjustments to protect true flower color",
        "Ajustes de cor/luz revertidos para proteger a cor real da flor"
      );
  }

  function translateReliabilityLabel(data) {
    if (!data) return "";
    const cs = data.color_summary || null;
    const fc = data.flower_counting || null;
    const mainC = cs && cs.main_flower_color ? cs.main_flower_color : null;
    const addCs = (cs && cs.additional_flower_colors) || [];

    if (data.status === "unsupported") return t("analysis.relUnsupported");
    if (data.status === "white_uncertain") return t("analysis.relWhiteAux");
    if (mainC && addCs.length === 0 && fc && fc.total_flowers > 0) {
      return t("analysis.relSingleVerified", {
        color: translateColor(mainC.class_id, mainC.flower_color_label),
        count: mainC.flower_count || fc.total_flowers,
      });
    }
    if (mainC && addCs.length > 0 && fc && fc.total_flowers > 0) {
      return t("analysis.relMultiVerified", {
        total: fc.total_flowers,
        cats: 1 + addCs.length,
      });
    }
    if (data.status === "uncertain" && cs && cs.uncertain_flower_count > 0) {
      return t("analysis.relUncertainColor", { count: cs.uncertain_flower_count });
    }
    return data.is_reliable ? t("analysis.relReliable") : t("analysis.relUncertain");
  }

  function translateExplanation(data) {
    if (!data) return "";
    if (currentLang === "en-US" && data.explanation) return data.explanation;
    const cs = data.color_summary || null;
    const fc = data.flower_counting || null;
    const mainC = cs && cs.main_flower_color ? cs.main_flower_color : null;
    const addCs = (cs && cs.additional_flower_colors) || [];
    const uncCnt = (cs && (cs.uncertain_or_obscured_count ?? cs.uncertain_flower_count)) || 0;

    if (data.status === "unsupported") return t("analysis.expUnsupported");
    if (mainC && addCs.length === 0 && fc && fc.total_flowers > 0) {
      const uncNote = uncCnt > 0 ? t("analysis.expSingleUncNote", { n: uncCnt }) : "";
      return t("analysis.expSingle", {
        total: fc.total_flowers,
        color: translateColor(mainC.class_id, mainC.flower_color_label),
        count: mainC.flower_count || fc.total_flowers,
        uncNote,
      });
    }
    if (mainC && addCs.length > 0 && fc && fc.total_flowers > 0) {
      const addStr = addCs
        .map((c) => `${translateColor(c.class_id, c.flower_color_label)} (${c.flower_count})`)
        .join(", ");
      return t("analysis.expMulti", {
        total: fc.total_flowers,
        mainColor: translateColor(mainC.class_id, mainC.flower_color_label),
        mainCount: mainC.flower_count,
        addColors: addStr,
      });
    }
    if (fc && fc.total_flowers > 0 && !mainC) {
      return t("analysis.expUncertainFlowers", { n: uncCnt || fc.total_flowers });
    }
    return data.explanation || "";
  }

  function translateUncertaintyReason(reason) {
    if (currentLang === "en-US" || !reason) return reason || "";
    let s = String(reason);
    s = s
      .replace(
        /No Kalanchoe blossom region detected/gi,
        "Nenhuma região de flor Kalanchoe detectada"
      )
      .replace(
        /White flowers are explicitly mapped to the auxiliary Uncertain state/gi,
        "Flores brancas são mapeadas explicitamente para o estado auxiliar Incerto"
      )
      .replace(
        /OOD cosine similarity/gi,
        "Similaridade cosseno OOD"
      )
      .replace(/below threshold/gi, "abaixo do limiar")
      .replace(/Low model confidence/gi, "Baixa confiança do modelo")
      .replace(/High prediction entropy/gi, "Alta entropia na predição")
      .replace(/Image appears flat or lacks floral texture/gi, "A imagem parece plana ou sem textura floral suficiente");
    return s;
  }

  function translateStagingStatus(status) {
    if (status === "pending_review") return t("dataset.statusPending");
    if (status === "approved") return t("dataset.statusApproved");
    if (status === "rejected") return t("dataset.statusRejected");
    return status || "";
  }

  function translateLimitation(text) {
    if (currentLang === "en-US" || !text) return text || "";
    const low = String(text).toLowerCase();
    if (low.includes("artificial visual proxy") || low.includes("biological bean")) {
      return "As cores das flores são proxies visuais artificiais e não representam patologia biológica real do feijoeiro.";
    }
    if (low.includes("white") && low.includes("sample")) {
      return "A categoria Branca ainda possui menor número de fotos originais verificadas do que as classes cromáticas principais.";
    }
    if (low.includes("yolo") || low.includes("bounding-box")) {
      return "A contagem individual em inflorescências muito densas se beneficia de detector supervisionado (YOLOv8) após ≥ 50 imagens com caixas verificadas.";
    }
    if (low.includes("small") || low.includes("test split")) {
      return "Métricas em conjuntos de teste pequenos apresentam variância estatística e devem ser acompanhadas conforme novas fotografias forem incorporadas.";
    }
    return text;
  }

  window.KalanchI18n = {
    DEFAULT_LANG,
    SUPPORTED,
    STORAGE_KEY,
    init,
    getLanguage: () => currentLang,
    setLanguage,
    toggleLanguage,
    onChange,
    t,
    applyTranslations,
    translateColor,
    translateDisplayLabel,
    translateBeanCondition,
    translateQualityStatus,
    translateQualityIssue,
    translateQualityRecommendations,
    translatePreprocessStep,
    translatePreprocessDetail,
    translateReliabilityLabel,
    translateExplanation,
    translateUncertaintyReason,
    translateStagingStatus,
    translateLimitation,
  };
})();
