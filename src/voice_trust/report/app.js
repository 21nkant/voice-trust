"use strict";
(() => {
  const $ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const calls = $(".call");
  const links = $("nav a");
  const bar = document.getElementById("tools");
  const severity = document.getElementById("severity");
  const rule = document.getElementById("rule");
  const scrub = document.getElementById("scrub");
  const clock = document.getElementById("clock");
  const play = document.getElementById("play");
  let current = null;
  let timer = null;
  bar.hidden = false;

  const rows = () => $(".row[data-x]", current);
  const cards = () => $(".card", current).filter((c) => !c.hidden);

  function seek(value) {
    const x = Number(value);
    let active = null;
    for (const row of rows()) {
      row.classList.remove("at");
      if (Number(row.dataset.x) <= x) active = row;
    }
    if (active) active.classList.add("at");
    const head = current.querySelector(".head");
    head.setAttribute("x1", String(x));
    head.setAttribute("x2", String(x));
    scrub.value = String(x);
    const span = Number(current.dataset.span);
    clock.textContent = current.dataset.timed === "1" ? ((span * x) / 1000 / 1000).toFixed(1) + " s" : "order only";
    return active;
  }

  function stop() {
    if (timer !== null) clearInterval(timer);
    timer = null;
    play.textContent = "Play";
  }

  function show(call) {
    stop();
    current = call;
    for (const c of calls) c.hidden = c !== call;
    links.forEach((a) => a.setAttribute("aria-current", String(a.hash === "#" + call.id)));
    seek(0);
  }

  function pick(card) {
    if (!card) return;
    const call = card.closest(".call");
    if (call !== current) show(call);
    $(".on").forEach((e) => e.classList.remove("on"));
    card.classList.add("on");
    const row = document.getElementById(card.dataset.row);
    if (row) {
      seek(row.dataset.x);
      $("mark", row).forEach((m) => m.classList.toggle("on", m.dataset.f.split(" ").includes(card.id)));
      row.scrollIntoView({ block: "center" });
    }
    card.scrollIntoView({ block: "nearest" });
  }

  function filter() {
    for (const card of $(".card")) {
      card.hidden = (severity.value && card.dataset.severity !== severity.value) || (rule.value && card.dataset.rule !== rule.value);
    }
  }

  function route() {
    const target = document.getElementById(location.hash.slice(1));
    if (!target) return show(calls[0]);
    if (target.classList.contains("card")) return pick(target);
    show(target.closest(".call") || calls[0]);
    if (target.classList.contains("row")) {
      seek(target.dataset.x);
      target.scrollIntoView({ block: "center" });
    }
  }

  severity.addEventListener("change", filter);
  rule.addEventListener("change", filter);
  scrub.addEventListener("input", () => {
    stop();
    const row = seek(scrub.value);
    if (row) row.scrollIntoView({ block: "nearest" });
  });
  play.addEventListener("click", () => {
    if (timer !== null) return stop();
    if (Number(scrub.value) >= 1000) seek(0);
    play.textContent = "Pause";
    timer = setInterval(() => {
      const x = Number(scrub.value) + 4;
      const row = seek(Math.min(x, 1000));
      if (row) row.scrollIntoView({ block: "nearest" });
      if (x >= 1000) stop();
    }, 60);
  });
  document.addEventListener("click", (e) => {
    const card = e.target.closest(".card");
    if (card && !e.target.closest("a")) pick(card);
    const mark = e.target.closest("mark");
    if (mark) pick(document.getElementById(mark.dataset.f.split(" ")[0]));
  });
  document.addEventListener("keydown", (e) => {
    if (e.target.closest("input,select") || e.ctrlKey || e.metaKey || e.altKey || (e.key !== "j" && e.key !== "k")) return;
    const list = cards();
    const at = list.findIndex((c) => c.classList.contains("on"));
    pick(list[e.key === "j" ? Math.min(at + 1, list.length - 1) : Math.max(at - 1, 0)]);
  });
  window.addEventListener("hashchange", route);
  route();
})();
