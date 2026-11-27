(function () {
  const $ = (id) => document.getElementById(id);
  const L = JSON.parse($("i18n").textContent);
  const S = JSON.parse($("state").textContent);
  const tr = (k, p) => (L[k] || k).replace(/\{(\w+)\}/g, (_, n) => (p && p[n] !== undefined ? p[n] : ""));
  const form = $("f"), drop = $("drop"), pick = $("pick"), go = $("go");
  let chosen = [];

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const dec = (v, nd = 1) => Number(v).toFixed(nd).replace(".", ",");

  function showFiles() {
    const mb = chosen.reduce((a, f) => a + f.size, 0) / 1e6;
    $("files").innerHTML = chosen.length
      ? `${tr("lab.chosen")}: ${chosen.slice(0, 4).map((f) => `<span class="mono">${esc(f.name)}</span>`).join(", ")}` +
        (chosen.length > 4 ? ` ${tr("lab.more", { n: chosen.length - 4 })}` : "") + ` · ${dec(mb)} MB`
      : "";
    go.disabled = !chosen.length || !!S.running;
  }

  drop.addEventListener("click", () => pick.click());
  pick.addEventListener("change", () => { chosen = [...pick.files]; showFiles(); });
  ["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (ev) => {
    chosen = [...ev.dataTransfer.files].filter((f) => /\.(csv|zip)$/i.test(f.name));
    showFiles();
  });

  function steps(stage, status) {
    $("progress").classList.remove("hidden");
    [...$("steps").children].forEach((li, i) => {
      li.className = status === "done" || i < stage ? "done" : (i === stage && status !== "error" ? "now" : "");
    });
  }

  function fail(msg) {
    $("error").textContent = msg;
    $("error").classList.remove("hidden");
    go.disabled = false;
  }

  async function poll(job) {
    let st;
    try { st = await (await fetch(`/soc/data/status/${job}`)).json(); } catch (e) { return setTimeout(() => poll(job), 2000); }
    steps(st.stage, st.status);
    if (st.status === "running") return setTimeout(() => poll(job), 1000);
    if (st.status === "error") return fail(`${tr("lab.err")}: ${st.error}`);
    $("upl").textContent = `${tr("lab.stage.done")} · ${dec(st.seconds)} ${tr("lab.sec")}`;
    setTimeout(() => location.reload(), 900);       // новый набор активен — перерисовываем всю страницу
  }

  form.addEventListener("submit", (ev) => {
    ev.preventDefault();
    $("error").classList.add("hidden");
    const fd = new FormData(form);
    fd.delete("files");
    chosen.forEach((f) => fd.append("files", f, f.name));
    go.disabled = true;
    steps(0, "running");
    const xhr = new XMLHttpRequest();                 // XHR, а не fetch: нужен прогресс загрузки больших файлов
    xhr.open("POST", "/soc/data/upload");
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) $("upl").textContent = tr("lab.upload_pct", { p: Math.round((e.loaded / e.total) * 100) });
    };
    xhr.onload = () => {
      let res = {};
      try { res = JSON.parse(xhr.responseText); } catch (e) { /* не JSON — ошибка сервера */ }
      if (xhr.status !== 200) { $("progress").classList.add("hidden"); return fail(res.error || `HTTP ${xhr.status}`); }
      $("upl").textContent = "";
      poll(res.job);
    };
    xhr.onerror = () => fail(`${tr("lab.err")}: network`);
    xhr.send(fd);
  });

  if (S.running) { go.disabled = true; poll(S.running); }
})();
