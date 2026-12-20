/* Unified i18n runtime for the 惯感知意 demo pages.
 *
 * Locale dictionaries live in ./i18n/<lang>.json and are keyed by the
 * Simplified Chinese source message id (msgid). zh-CN is the identity mapping
 * (the msgid already is Simplified Chinese), so it needs no dictionary file.
 * Translations support optional {name} placeholders filled from params.
 *
 * HTML usage:
 *   <h2 data-i18n="赛后数据分析">赛后数据分析</h2>
 *   <input data-i18n-placeholder="搜索行号…" placeholder="搜索行号…" />
 *   <span data-i18n-title="..." title="..."></span>
 *   <p data-i18n-html="含 <b>标记</b> 的文案"></p>
 *   <select data-lang-select></select>
 *
 * JS usage:
 *   const message = I18N.t("识别完成：{n} 条样本", { n: 10 });
 *   I18N.onChange((lang) => {  // re-render dynamic text after switching });
 *   await I18N.setLang("en");
 */
(function () {
  "use strict";

  const SUPPORTED = ["zh-CN", "zh-TW", "en"];
  const LABELS = { "zh-CN": "简体中文", "zh-TW": "繁體中文", "en": "English" };
  const STORAGE_KEY = "kpy.lang";
  const DEFAULT_LANG = "zh-CN";

  const dicts = Object.create(null); // lang -> { msgid: translation }
  const listeners = [];
  let current = DEFAULT_LANG;

  /** Return whether a language code is supported.
   * @param {string} lang Language code such as "en" or "zh-TW".
   * @returns {boolean} True when the code is in SUPPORTED.
   * @example isSupported("en"); // true
   */
  function isSupported(lang) {
    return SUPPORTED.indexOf(lang) !== -1;
  }

  /** Read the persisted language from localStorage.
   * @returns {string|null} Stored language code, or null when unset/invalid.
   * @example const saved = getStored();
   */
  function getStored() {
    try {
      const v = localStorage.getItem(STORAGE_KEY);
      return isSupported(v) ? v : null;
    } catch (err) {
      return null;
    }
  }

  /** Persist the chosen language to localStorage (best effort).
   * @param {string} lang Language code to store.
   * @returns {void}
   * @example storeLang("zh-TW");
   */
  function storeLang(lang) {
    try {
      localStorage.setItem(STORAGE_KEY, lang);
    } catch (err) {
      /* Storage may be unavailable (private mode); switching still works. */
    }
  }

  /** Fill {name} placeholders in a template string.
   * @param {string} template Text containing optional {name} tokens.
   * @param {Object<string, *>} params Values keyed by placeholder name.
   * @returns {string} Template with known placeholders replaced.
   * @example interpolate("Hi {name}", { name: "Aya" }); // "Hi Aya"
   */
  function interpolate(template, params) {
    if (!params) return template;
    return template.replace(/\{(\w+)\}/g, function (match, key) {
      return Object.prototype.hasOwnProperty.call(params, key)
        ? String(params[key])
        : match;
    });
  }

  /** Translate a Simplified Chinese msgid into the active language.
   * @param {string} msgid Simplified Chinese source text (may contain {name}).
   * @param {Object<string, *>} [params] Values for {name} placeholders.
   * @returns {string} Translated text, falling back to the msgid.
   * @example t("已完成手势 {n}", { n: 3 }); // "Completed 3 gestures"
   */
  function t(msgid, params) {
    if (msgid == null) return "";
    let out = String(msgid);
    if (current !== DEFAULT_LANG) {
      const dict = dicts[current];
      if (dict && Object.prototype.hasOwnProperty.call(dict, out)) {
        out = dict[out];
      }
    }
    return interpolate(out, params);
  }

  /** Translate every declarative element under root and sync selectors.
   * @param {ParentNode} [root] Subtree to translate; defaults to the document.
   * @returns {void}
   * @example I18N.apply(document.getElementById("panel"));
   */
  function apply(root) {
    const scope = root || document;
    if (scope && scope.querySelectorAll) {
      scope.querySelectorAll("[data-i18n]").forEach(function (el) {
        el.textContent = t(el.getAttribute("data-i18n"));
      });
      scope.querySelectorAll("[data-i18n-html]").forEach(function (el) {
        el.innerHTML = t(el.getAttribute("data-i18n-html"));
      });
      scope.querySelectorAll("[data-i18n-placeholder]").forEach(function (el) {
        el.setAttribute("placeholder", t(el.getAttribute("data-i18n-placeholder")));
      });
      scope.querySelectorAll("[data-i18n-title]").forEach(function (el) {
        el.setAttribute("title", t(el.getAttribute("data-i18n-title")));
      });
      scope.querySelectorAll("[data-i18n-aria-label]").forEach(function (el) {
        el.setAttribute("aria-label", t(el.getAttribute("data-i18n-aria-label")));
      });
    }
    document.querySelectorAll("[data-lang-select]").forEach(function (sel) {
      if (sel.value !== current) sel.value = current;
    });
    /* Reflect the active language for CSS and screen readers. */
    document.documentElement.lang = current;
  }

  /** Notify registered listeners that the language changed.
   * @returns {void}
   * @example notify();
   */
  function notify() {
    listeners.slice().forEach(function (cb) {
      try {
        cb(current);
      } catch (err) {
        console.error("[i18n] listener failed:", err);
      }
    });
  }

  /** Fetch and cache the dictionary for a non-default language.
   * @param {string} lang Language code to load.
   * @returns {Promise<void>} Resolves once the dictionary is cached.
   * @example await loadDict("en");
   */
  function loadDict(lang) {
    if (lang === DEFAULT_LANG) return Promise.resolve();
    if (dicts[lang]) return Promise.resolve();
    return fetch("i18n/" + lang + ".json")
      .then(function (res) {
        if (!res.ok) throw new Error("i18n dictionary load failed: " + lang);
        return res.json();
      })
      .then(function (json) {
        dicts[lang] = json || {};
      });
  }

  /** Switch the active language, persist it and re-translate the page.
   * @param {string} lang Target language code; unsupported codes fall back.
   * @param {{skipLoad?: boolean}} [opts] Internal options.
   * @returns {Promise<string>} The language code that became active.
   * @example await I18N.setLang("zh-TW");
   */
  async function setLang(lang, opts) {
    if (!isSupported(lang)) lang = DEFAULT_LANG;
    if (!(opts && opts.skipLoad === true)) {
      try {
        await loadDict(lang);
      } catch (err) {
        console.error("[i18n]", err);
        lang = DEFAULT_LANG;
      }
    }
    current = lang;
    storeLang(lang);
    apply(document);
    notify();
    return lang;
  }

  /** Register a callback fired whenever the language changes.
   * @param {(lang: string) => void} cb Listener receiving the new language code.
   * @returns {void}
   * @example I18N.onChange(() => renderDynamicLabels());
   */
  function onChange(cb) {
    if (typeof cb === "function") listeners.push(cb);
  }

  /** Populate and wire every [data-lang-select] element in the document.
   * @returns {void}
   * @example wireSelectors();
   */
  function wireSelectors() {
    document.querySelectorAll("[data-lang-select]").forEach(function (sel) {
      if (sel.dataset.i18nWired === "1") return;
      sel.dataset.i18nWired = "1";
      if (!sel.options.length) {
        SUPPORTED.forEach(function (code) {
          const opt = document.createElement("option");
          opt.value = code;
          opt.textContent = LABELS[code];
          sel.appendChild(opt);
        });
      }
      sel.value = current;
      sel.addEventListener("change", function () {
        setLang(sel.value);
      });
    });
  }

  /* Pick the initial language synchronously so early t() calls already use the
   * stored choice once its dictionary finishes loading. */
  current = getStored() || DEFAULT_LANG;

  /** Promise resolved after the initial dictionary is loaded and DOM applied. */
  const ready = (async function () {
    if (document.readyState === "loading") {
      await new Promise(function (resolve) {
        document.addEventListener("DOMContentLoaded", resolve, { once: true });
      });
    }
    wireSelectors();
    if (current !== DEFAULT_LANG) {
      try {
        await loadDict(current);
      } catch (err) {
        console.error("[i18n]", err);
        current = DEFAULT_LANG;
      }
    }
    apply(document);
    /* Let page scripts re-render JS-generated text with the loaded dictionary. */
    notify();
  })();

  window.I18N = {
    t: t,
    apply: apply,
    setLang: setLang,
    onChange: onChange,
    ready: ready,
    get lang() {
      return current;
    },
    SUPPORTED: SUPPORTED,
    LABELS: LABELS,
  };
})();
