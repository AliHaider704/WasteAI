// File: frontend/js/features/evidence.js
// P06: inside Details mode, show an interactive deduplicated reasoning diagram.
import { onCard } from "./card-hook.js";
import { getCategories } from "../api.js";
import { getLang, plain } from "../i18n.js";
import { loadLabels, labelFor, loadSourceNames, sourceName } from "../labels.js";
export const styles = true;

const NS = "http://www.w3.org/2000/svg";

// "source:label>category_id" or "group_fallback". Anything else is skipped.
function parseReason(list, finalId) {
  const rows = [];
  if (!Array.isArray(list)) return rows;
  list.forEach((item) => {
    if (typeof item !== "string") return;
    if (item === "group_fallback") {
      if (finalId) rows.push({ fallback: true, src: "group", label: "", cat: finalId });
      return;
    }
    const colon = item.indexOf(":");
    const arrow = item.lastIndexOf(">");
    if (colon < 1 || arrow < colon + 2) return;
    const src = item.slice(0, colon);
    const label = item.slice(colon + 1, arrow);
    const cat = item.slice(arrow + 1).trim();
    if (src && label && cat) rows.push({ src, label, cat });
  });
  rows.sort((a, b) => (
    a.cat.localeCompare(b.cat) ||
    (a.fallback ? 1 : 0) - (b.fallback ? 1 : 0) ||
    a.src.localeCompare(b.src) ||
    a.label.localeCompare(b.label)
  ));
  return rows;
}

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}

function btn(cls, text) {
  const b = el("button", cls, text);
  b.type = "button";
  b.setAttribute("aria-pressed", "false");
  return b;
}

function yAt(rect, wrapRect, slot) {
  if (!slot || slot.n <= 1) return rect.top + rect.height / 2 - wrapRect.top;
  const frac = 0.22 + (0.56 * slot.i) / (slot.n - 1);
  return rect.top + rect.height * frac - wrapRect.top;
}

function link(a, b, wrap, outSlot, inSlot) {
  const w = wrap.getBoundingClientRect();
  const ra = a.getBoundingClientRect();
  const rb = b.getBoundingClientRect();
  const sideways = rb.left >= ra.right - 1 || rb.right <= ra.left + 1;
  if (sideways) {
    const toRight = rb.left >= ra.right - 1;
    const x1 = (toRight ? ra.right : ra.left) - w.left;
    const x2 = (toRight ? rb.left : rb.right) - w.left;
    const y1 = yAt(ra, w, outSlot);
    const y2 = yAt(rb, w, inSlot);
    const mx = (x1 + x2) / 2;
    return `M${x1} ${y1}C${mx} ${y1} ${mx} ${y2} ${x2} ${y2}`;
  }
  const x1 = ra.left + ra.width / 2 - w.left;
  const x2 = rb.left + rb.width / 2 - w.left;
  const y1 = ra.bottom - w.top;
  const y2 = rb.top - w.top;
  const my = (y1 + y2) / 2;
  return `M${x1} ${y1}C${x1} ${my} ${x2} ${my} ${x2} ${y2}`;
}

export default function init(ctx) {
  const { t, store } = ctx;
  let lastCard = null;
  let lastResult = null;

  function unmount(card) {
    if (!card) return;
    if (typeof card._evidenceCleanup === "function") {
      card._evidenceCleanup();
      delete card._evidenceCleanup;
    }
    card.querySelectorAll(".f-evidence").forEach((n) => n.remove());
  }

  async function build(card, result, host) {
    const rows = parseReason(result.reason, result.category && result.category.id);
    if (!rows.length) return null;
    let cats = [];
    try {
      const data = await getCategories(getLang());
      cats = Array.isArray(data) ? data : (data && data.categories) || [];
    } catch {
      cats = [];
    }
    await Promise.all([loadLabels(), loadSourceNames()]);
    if (!card.isConnected || !host.isConnected) return null;
    unmount(card);

    const catName = (id) => { const c = cats.find((x) => x.id === id); return c ? plain(c.name) : ""; };
    const srcLabel = (id) => sourceName(id) || id;
    const lblFor = (r) => (r.label === r.cat && catName(r.cat)) || labelFor(r.label);

    const root = el("section", "f-evidence");
    root.tabIndex = -1;
    const head = el("div", "f-evidence__bar");
    head.append(el("h4", "f-evidence__title", t("f.evidence.title")));
    const clearBtn = el("button", "f-evidence__clear", t("f.evidence.clear"));
    clearBtn.type = "button";
    clearBtn.hidden = true;
    head.append(clearBtn);
    root.append(head);

    const callout = el("p", "f-evidence__callout", t("f.evidence.hint"));
    callout.setAttribute("role", "status");
    callout.setAttribute("aria-live", "polite");
    root.append(callout);

    const board = el("div", "f-evidence__board");
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("class", "f-evidence__lines");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("focusable", "false");
    board.append(svg);

    const colSeen = el("div", "f-evidence__col");
    const colRule = el("div", "f-evidence__col");
    const colCat = el("div", "f-evidence__col");
    [[colSeen, "f.evidence.col_seen"], [colRule, "f.evidence.col_rule"], [colCat, "f.evidence.col_cat"]].forEach(([c, k]) => {
      c.append(el("p", "f-evidence__head", t(k)));
    });
    const stackSeen = el("div", "f-evidence__stack");
    const stackRule = el("div", "f-evidence__stack f-evidence__stack--mid");
    const stackCat = el("div", "f-evidence__stack f-evidence__stack--mid");
    colSeen.append(stackSeen);
    colRule.append(stackRule);
    colCat.append(stackCat);

    const ruleBoxes = new Map();
    const catBoxes = new Map();
    const catEdges = new Set();
    const edges = [];
    const nodes = new Set();
    const plainList = el("ul", "f-list f-list--plain f-evidence__text");

    const descFor = (r) => {
      const name = catName(r.cat) || r.cat;
      if (r.fallback) return t("f.evidence.list_group", { cat: name });
      return `${srcLabel(r.src)}: ${t("f.evidence.list_item", { label: lblFor(r), cat: name })}`;
    };

    rows.forEach((r) => {
      const name = catName(r.cat) || r.cat;
      const seen = btn("f-evidence__box f-evidence__box--btn");
      if (r.fallback) {
        seen.append(el("span", "f-evidence__tag", t("f.evidence.tag_group")));
      } else {
        const bdi = document.createElement("bdi");
        bdi.dir = "ltr";
        bdi.translate = false;
        bdi.textContent = srcLabel(r.src);
        seen.append(bdi, document.createElement("br"), lblFor(r));
      }
      stackSeen.append(seen);
      nodes.add(seen);

      const ruleKey = `${r.fallback ? "g" : "l"}:${r.cat}`;
      let rule = ruleBoxes.get(ruleKey);
      if (!rule) {
        rule = btn("f-evidence__box f-evidence__box--btn f-evidence__box--rule", t(r.fallback ? "f.evidence.rule_group" : "f.evidence.rule"));
        ruleBoxes.set(ruleKey, rule);
        stackRule.append(rule);
        nodes.add(rule);
      }

      let cb = catBoxes.get(r.cat);
      if (!cb) {
        cb = btn("f-evidence__box f-evidence__box--btn f-evidence__box--cat", name);
        catBoxes.set(r.cat, cb);
        stackCat.append(cb);
        nodes.add(cb);
      }

      const summary = descFor(r);
      const triId = `p${edges.length}`;
      const addEdge = (a, b, groupId) => {
        const g = document.createElementNS(NS, "g");
        g.setAttribute("class", "f-evidence__edge");
        const line = document.createElementNS(NS, "path");
        line.setAttribute("class", "f-evidence__line");
        line.setAttribute("pathLength", "1");
        line.setAttribute("fill", "none");
        const hit = document.createElementNS(NS, "path");
        hit.setAttribute("class", "f-evidence__hit");
        hit.setAttribute("fill", "none");
        g.append(line, hit);
        svg.append(g);
        const edge = { a, b, g, line, hit, seen, rule, cb, triId: groupId, summary };
        edges.push(edge);
        return edge;
      };

      addEdge(seen, rule, triId);
      const k2 = `${ruleKey}>${r.cat}`;
      if (!catEdges.has(k2)) {
        catEdges.add(k2);
        addEdge(rule, cb, `rc:${ruleKey}`);
      }

      const li = document.createElement("li");
      if (r.fallback) {
        li.textContent = t("f.evidence.list_group", { cat: name });
      } else {
        li.append(t("f.evidence.list_item", { label: lblFor(r), cat: name }));
        const bdi = document.createElement("bdi");
        bdi.dir = "ltr";
        bdi.translate = false;
        bdi.textContent = srcLabel(r.src);
        li.prepend(bdi, " ");
      }
      plainList.append(li);
    });

    board.append(colSeen, colRule, colCat);
    root.append(board, plainList);
    host.append(root);

    let activeKey = "";
    let lastFocusNode = null;
    function clearSelection() {
      const moveFocus = document.activeElement === clearBtn;
      applySelection("", new Set(), new Set(), t("f.evidence.hint"), null);
      if (moveFocus) (lastFocusNode && lastFocusNode.isConnected ? lastFocusNode : root).focus();
      lastFocusNode = null;
    }

    function applySelection(key, pickedNodes, pickedEdges, text, originNode) {
      if (key && key === activeKey) {
        activeKey = "";
        pickedNodes = new Set();
        pickedEdges = new Set();
        text = t("f.evidence.hint");
      } else {
        activeKey = key;
        if (originNode) lastFocusNode = originNode;
      }
      root.classList.toggle("has-selection", Boolean(activeKey));
      clearBtn.hidden = !activeKey;
      callout.textContent = text || t("f.evidence.hint");
      nodes.forEach((n) => {
        const on = pickedNodes.has(n);
        n.classList.toggle("is-active", on);
        n.setAttribute("aria-pressed", String(on));
      });
      edges.forEach((e) => e.g.classList.toggle("is-active", pickedEdges.has(e)));
    }

    function selectByNode(node) {
      const matched = edges.filter((e) => e.a === node || e.b === node);
      if (!matched.length) return;
      const pNodes = new Set([node]);
      const pEdges = new Set();
      const first = matched.find((e) => e.a === node) || matched[0];
      edges.forEach((e) => {
        const isRule = node.classList.contains("f-evidence__box--rule") && e.rule === node;
        const isCat = node.classList.contains("f-evidence__box--cat") && e.cb === node;
        if (e.a === node || e.b === node || isRule || isCat) {
          pEdges.add(e);
          pNodes.add(e.a);
          pNodes.add(e.b);
        }
      });
      if (first && node === first.seen) {
        edges.forEach((e) => {
          if (e.a === first.rule && e.b === first.cb) {
            pEdges.add(e);
            pNodes.add(e.cb);
          }
        });
        applySelection(`s:${first.triId}`, pNodes, pEdges, first.summary, node);
        return;
      }
      const uniqueSummaries = [...new Set(edges.filter((e) => pEdges.has(e) && e.a !== e.rule).map((e) => e.summary))];
      const text = uniqueSummaries.length === 1 ? uniqueSummaries[0] : `${node.textContent.trim()} (${uniqueSummaries.length})`;
      applySelection(`n:${[...nodes].indexOf(node)}`, pNodes, pEdges, text, node);
    }

    nodes.forEach((n) => n.addEventListener("click", () => selectByNode(n)));
    edges.forEach((e) => {
      e.hit.addEventListener("click", () => {
        if (e.a === e.rule) {
          selectByNode(e.rule);
          return;
        }
        const pNodes = new Set([e.seen, e.rule, e.cb]);
        const pEdges = new Set(edges.filter((x) => x.seen === e.seen || (x.a === e.rule && x.b === e.cb)));
        applySelection(`e:${e.triId}`, pNodes, pEdges, e.summary, e.seen);
      });
    });
    clearBtn.addEventListener("click", clearSelection);

    const ac = new AbortController();
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && activeKey && root.isConnected) clearSelection();
    }, { signal: ac.signal });

    const outSlots = new Map();
    const inSlots = new Map();
    const byOut = new Map();
    const byIn = new Map();
    edges.forEach((e) => {
      if (!byOut.has(e.a)) byOut.set(e.a, []);
      if (!byIn.has(e.b)) byIn.set(e.b, []);
      byOut.get(e.a).push(e);
      byIn.get(e.b).push(e);
    });
    byOut.forEach((arr) => arr.forEach((e, i) => outSlots.set(e, { i, n: arr.length })));
    byIn.forEach((arr) => arr.forEach((e, i) => inSlots.set(e, { i, n: arr.length })));

    const draw = () => {
      const w = board.getBoundingClientRect();
      if (w.width <= 0) return;
      svg.setAttribute("width", String(Math.round(w.width)));
      svg.setAttribute("height", String(Math.round(w.height)));
      svg.setAttribute("viewBox", `0 0 ${Math.round(w.width)} ${Math.round(w.height)}`);
      edges.forEach((e) => {
        const d = link(e.a, e.b, board, outSlots.get(e), inSlots.get(e));
        e.line.setAttribute("d", d);
        e.hit.setAttribute("d", d);
      });
    };
    const safeDraw = () => { if (board.getBoundingClientRect().width > 0) draw(); };
    safeDraw();
    requestAnimationFrame(safeDraw);
    const detailsEl = host.closest("details") || host;
    if (detailsEl && detailsEl.tagName === "DETAILS") {
      detailsEl.addEventListener("toggle", () => { if (detailsEl.open) requestAnimationFrame(safeDraw); }, { signal: ac.signal });
    }
    if (!result.hazard) requestAnimationFrame(() => root.classList.add("is-drawn"));
    else root.classList.add("is-static");
    let ro = null;
    if ("ResizeObserver" in window) {
      ro = new ResizeObserver(safeDraw);
      ro.observe(board);
    }
    card._evidenceCleanup = () => {
      ac.abort();
      if (ro) ro.disconnect();
    };
    return root;
  }

  function sync(card, result, forceOn) {
    if (!card || !result) return;
    lastCard = card;
    lastResult = result;
    const host = card.querySelector(".f-details");
    const on = typeof forceOn === "boolean" ? forceOn : (Boolean(host) || store.get("details-mode", false) === true);
    if (!on || !host) {
      unmount(card);
      return;
    }
    if (host.querySelector(".f-evidence") || host.dataset.evidence === "1") return;
    host.dataset.evidence = "1";
    build(card, result, host).catch((err) => {
      delete host.dataset.evidence;
      if (typeof console !== "undefined" && console.warn) console.warn("evidence:", err);
    });
  }

  document.addEventListener("wasteai:details", (e) => {
    const det = (e && e.detail) || {};
    const card = det.card || lastCard || document.querySelector(".result__card");
    const result = det.result || lastResult;
    if (!det.on) { unmount(card); return; }
    sync(card, result, true);
  });

  onCard((card, result) => sync(card, result));
}
