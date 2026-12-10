// File: frontend/js/features/transparency.js
// F25: Details & reasoning diagram toggle mounted inside "Why this result?". Zero inline styles.
import { onCard } from "./card-hook.js";
import { loadSourceNames, sourceName } from "../labels.js";
export const styles = "explain";

export default function init(ctx) {
  const { t, store } = ctx;
  let on = store.get("details-mode", false) === true;
  let lastCard = null;
  let lastResult = null;
  let renderGen = 0;

  function ensureToggle(why) {
    let wrap = why.querySelector(".f-details-bar");
    if (!wrap) {
      wrap = document.createElement("div");
      wrap.className = "f-details-bar";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn f-details-toggle";
      btn.innerHTML = '<svg class="icon" aria-hidden="true"><use href="assets/icons.svg#info"></use></svg><span></span>';
      btn.addEventListener("click", async () => {
        on = !on;
        if (on) store.set("details-mode", true);
        else store.remove("details-mode");
        const { store: api } = await import("../api.js");
        const card = lastCard || document.querySelector(".result__card");
        if (on && why.tagName === "DETAILS") why.open = true;
        await decorate(card, lastResult || api.result || {});
      });
      wrap.append(btn);
      why.append(wrap);
    }
    const btn = wrap.querySelector(".f-details-toggle");
    btn.setAttribute("aria-pressed", String(on));
    btn.querySelector("span").textContent = t("f.transparency.toggle");
    return wrap;
  }

  async function decorate(card, result) {
    if (!card) return;
    lastCard = card;
    lastResult = result;
    const seq = ++renderGen;
    card.querySelectorAll(".f-details").forEach((n) => n.remove());
    const why = card.querySelector(".result__why") || card;
    const bar = ensureToggle(why);
    if (!on) {
      document.dispatchEvent(new CustomEvent("wasteai:details", { detail: { on: false, card, result } }));
      return;
    }
    await loadSourceNames();
    if (seq !== renderGen || !card.isConnected || !on) return;
    card.querySelectorAll(".f-details").forEach((n) => n.remove());
    const box = document.createElement("div");
    box.className = "f-details";
    const h = document.createElement("h3");
    h.textContent = t("f.transparency.title");
    box.append(h);
    const list = document.createElement("ul");
    list.className = "f-list f-list--plain";
    const srcs = result.sources || [];
    srcs.forEach((s) => {
      const parts = [t(s.ok ? "f.transparency.ok" : "f.transparency.failed")];
      if (s.top && s.top[0] && typeof s.top[0].score === "number") parts.push(t("f.transparency.score", { n: Math.round(s.top[0].score * 100) }));
      if (typeof s.elapsed_ms === "number") parts.push(t("f.transparency.ms", { n: s.elapsed_ms }));
      const li = document.createElement("li");
      const bdi = document.createElement("bdi");
      bdi.dir = "ltr";
      bdi.translate = false;
      bdi.textContent = sourceName(s.name) || s.name;
      li.append(bdi, `: ${parts.join(", ")}`);
      list.append(li);
    });
    box.append(list);
    if (srcs.length && srcs[0].elapsed_ms === null) {
      const p = document.createElement("p");
      p.textContent = t("f.transparency.cache");
      box.append(p);
    }
    if (typeof result.elapsed_ms === "number") {
      const p = document.createElement("p");
      p.textContent = t("f.transparency.total", { n: result.elapsed_ms });
      box.append(p);
    }
    bar.after(box);
    document.dispatchEvent(new CustomEvent("wasteai:details", { detail: { on: true, card, result } }));
  }

  ctx.on("i18n:change", () => {
    if (lastCard && lastCard.isConnected) decorate(lastCard, lastResult || {});
  });
  onCard(decorate);
}
