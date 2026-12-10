// File: frontend/js/features/kids.js
// F30: header toggle, data-kids="on" on <html> (kids.css). Turns easy-read on while active; hazard warnings stay visible.
export const styles = true;

export default function init(ctx) {
  const { t, store } = ctx;
  const host = ctx.slot("header-tools");
  if (!host) return;
  const root = document.documentElement;
  let on = store.get("kids", false) === true;
  let hadReadable = false;

  const b = document.createElement("button");
  b.type = "button";
  b.className = "icon-btn";
  const NS = "http://www.w3.org/2000/svg";
  // An open book: the mode is about simple reading and learning.
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(NS, "use");
  use.setAttribute("href", "assets/icons.svg#kids");
  svg.append(use);
  const label = document.createElement("span");
  label.className = "menu-item__label";
  b.append(svg, label);

  function apply() {
    if (on) {
      hadReadable = root.dataset.readable === "on";
      root.dataset.kids = "on";
      root.dataset.readable = "on";
    } else {
      delete root.dataset.kids;
      if (!hadReadable) delete root.dataset.readable;
    }
    b.setAttribute("aria-pressed", String(on));
    label.textContent = t("f.kids.toggle");
  }
  b.addEventListener("click", () => {
    on = !on;
    if (on) store.set("kids", true);
    else store.remove("kids");
    apply();
  });
  host.append(b);
  ctx.on("i18n:change", apply);
  apply();
}
