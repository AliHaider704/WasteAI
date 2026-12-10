// File: frontend/js/menu.js
// Settings & Tools menu popover in the 3-button header (toggle, Escape, outside click, route close).

function menuEls() {
  return {
    btn: document.querySelector('[data-action="menu"]'),
    panel: document.getElementById("tools-menu"),
  };
}

export function setMenuOpen(open, restoreFocus = false) {
  const { btn, panel } = menuEls();
  if (!btn || !panel) return;
  panel.hidden = !open;
  btn.setAttribute("aria-expanded", String(open));
  if (open) {
    const closeBtn = panel.querySelector('[data-action="menu-close"]');
    if (closeBtn) closeBtn.focus();
  } else if (restoreFocus) {
    btn.focus();
  }
}

document.addEventListener("click", (e) => {
  const { btn, panel } = menuEls();
  if (!btn || !panel) return;
  if (e.target.closest('[data-action="menu"]')) {
    setMenuOpen(panel.hidden);
    return;
  }
  if (e.target.closest('[data-action="menu-close"]')) {
    setMenuOpen(false, true);
    return;
  }
  if (e.target.closest('[data-action="search"]')) {
    if (!panel.hidden) setMenuOpen(false);
    return;
  }
  if (!panel.hidden && !panel.contains(e.target) && !e.target.closest("dialog")) {
    setMenuOpen(false);
  }
});

document.addEventListener("keydown", (e) => {
  const { panel } = menuEls();
  if (e.key === "Escape" && panel && !panel.hidden) {
    setMenuOpen(false, true);
  }
});

window.addEventListener("hashchange", () => {
  const { panel } = menuEls();
  if (panel && !panel.hidden) setMenuOpen(false);
});
