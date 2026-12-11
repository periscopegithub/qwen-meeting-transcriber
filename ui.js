(() => {
  if (window.QwenUI) return;
  const key = "qwen-meeting-theme";
  const localeKey = "qwen-meeting-locale";
  const media = window.matchMedia("(prefers-color-scheme: dark)");
  let mode = "system";
  try { mode = localStorage.getItem(key) || "system"; } catch (_) {}
  if (!["system", "light", "dark"].includes(mode)) mode = "system";
  const apply = () => {
    if (!document.body) return;
    const dark = mode === "dark" || (mode === "system" && media.matches);
    document.body.classList.toggle("dark", dark);
    document.documentElement.dataset.qwenTheme = dark ? "dark" : "light";
    document.documentElement.style.colorScheme = dark ? "dark" : "light";
  };
  window.QwenUI = {
    getTheme: () => mode,
    getLocale: () => { try { return localStorage.getItem(localeKey) === "zh-Hant" ? "zh-Hant" : "en"; } catch (_) { return "en"; } },
    setLocale: value => { const locale = value === "zh-Hant" ? "zh-Hant" : "en"; try { localStorage.setItem(localeKey, locale); } catch (_) {} document.documentElement.lang = locale; },
    setTheme: value => { mode = ["system", "light", "dark"].includes(value) ? value : "system"; try { localStorage.setItem(key, mode); } catch (_) {} apply(); },
    applyTheme: apply
  };
  media.addEventListener("change", apply);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", apply, {once:true});
  apply();
  new MutationObserver(() => {
    const expected = mode === "dark" || (mode === "system" && media.matches);
    if (document.body && document.body.classList.contains("dark") !== expected) apply();
  }).observe(document.body || document.documentElement, {attributes:true, attributeFilter:["class"]});
  let focusAttempts = 0;
  const watchErrors = () => {
    const panel = document.getElementById("qm-alert");
    if (!panel) { if (++focusAttempts < 60) requestAnimationFrame(watchErrors); return; }
    new MutationObserver(() => {
      const error = panel.querySelector(".qm-alert.error[role='alert']");
      if (error) error.focus({preventScroll:false});
    }).observe(panel, {childList:true, subtree:true});
  };
  watchErrors();
  window.addEventListener("beforeunload", event => {
    const dirty = document.querySelector("#qm-dirty [data-unsaved='true']");
    if (dirty) { event.preventDefault(); event.returnValue = ""; }
  });
})();
