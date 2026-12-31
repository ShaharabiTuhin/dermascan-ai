/*
 * main.js - upload, preview, analyse, render.
 * The server does all the thinking; this file only moves the
 * photo there and draws what comes back. No photo is kept in
 * the page after analysis, and none is ever sent anywhere else.
 */
"use strict";

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const preview = document.getElementById("preview");
const dzText = document.getElementById("dz-text");
const btnScan = document.getElementById("btn-scan");
const statusEl = document.getElementById("status");
let chosenFile = null;

const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
function setStatus(text, isError) {
  statusEl.textContent = text || "";
  statusEl.classList.toggle("error", !!isError);
  if (isError && !reducedMotion) { statusEl.classList.remove("shake"); void statusEl.offsetWidth; statusEl.classList.add("shake"); }
}

let previewUrl = null;
function choose(file) {
  if (!file) return;
  const okTypes = ["image/jpeg", "image/png", "image/webp"];
  const okExt = /\.(jpe?g|png|webp)$/i.test(file.name || "");
  if (!okTypes.includes(file.type) && !okExt) {
    setStatus("Please choose a JPG, PNG or WebP image.", true);
    return;
  }
  if (file.size > 8 * 1024 * 1024) {
    setStatus("That photo is larger than 8 MB.", true);
    return;
  }
  chosenFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  preview.src = previewUrl;
  preview.hidden = false;
  dzText.hidden = true;
  btnScan.disabled = false;
  setStatus(file.name + " - ready to analyse.");
}

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
});
fileInput.addEventListener("change", () => choose(fileInput.files[0]));

for (const evt of ["dragenter", "dragover"]) {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault(); dropzone.classList.add("over");
  });
}
for (const evt of ["dragleave", "drop"]) {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault(); dropzone.classList.remove("over");
  });
}
dropzone.addEventListener("drop", (e) =>
  choose(e.dataTransfer.files[0]));

/* ---------------- analysis ---------------- */

btnScan.addEventListener("click", async () => {
  if (!chosenFile) return;
  btnScan.disabled = true;
  const sk=document.getElementById("result-skeleton"); if(sk) sk.hidden=false;
  btnScan.innerHTML = '<span class="spinner"></span>Analysing...';
  const useGemini = document.getElementById("gemini-consent")?.checked;
  setStatus(useGemini
    ? "Sending the photo to Gemini for visual observations..."
    : "Analysing... the first scan can take a few seconds while the model warms up.");

  const form = new FormData();
  form.append("image", chosenFile);
  if (useGemini) {
    form.append("analysis_mode", "gemini");
    form.append("gemini_consent", "1");
  }

  const abcdeBoxes = document.querySelectorAll(".abcde-cb:checked");
  const abcdeCount = abcdeBoxes.length;
  form.append("abcde_count", abcdeCount);

  try {
    const res = await fetch("/api/predict", { method: "POST", body: form });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || "Something went wrong.");
    renderResult(data, abcdeCount);
    setStatus("\u2713 Done.");
    loadHistory();
    document.getElementById("result").scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth" });
  } catch (err) {
    setStatus(err.message, true);
  } finally {
    const sk=document.getElementById("result-skeleton"); if(sk) sk.hidden=true;
    btnScan.disabled = false;
    btnScan.textContent = "Analyse photo";
  }
});

function renderResult(data, abcdeCount) {
  document.getElementById("result-empty").hidden = true;
  const box = document.getElementById("result");
  box.hidden = false;

  // Quality warnings
  const qwEl = document.getElementById("quality-warnings");
  if (data.quality_warnings && data.quality_warnings.length > 0) {
    qwEl.hidden = false;
    qwEl.textContent = "";
    const strong=document.createElement("strong"); strong.textContent="Image quality note:";
    const ul=document.createElement("ul");
    for (const w of data.quality_warnings) { const li=document.createElement("li"); li.textContent=w; ul.appendChild(li); }
    qwEl.append(strong, ul);
  } else {
    qwEl.hidden = true;
    qwEl.innerHTML = "";
  }

  const rankedResult = document.getElementById("ranked-result");
  const bars = document.getElementById("bars");
  const demoNotice = document.getElementById("demo-notice");
  const observationsPanel = document.getElementById("gemini-observations");
  const resultMeta = document.getElementById("result-meta");
  const printButton = /* Demo sample: illustrative only, clearly labelled, never saved. */
document.getElementById("btn-demo-sample").addEventListener("click", () => {
  const sample = [
    ["Melanocytic nevus (mole)", "low", 0.62,
     "An ordinary mole. The vast majority of moles are harmless.",
     "Keep an eye on it: change is a reason to get it checked."],
    ["Benign keratosis", "low", 0.18,
     "A harmless, wart-like growth.", "Mention it at your next check-up."],
    ["Basal cell carcinoma", "high", 0.08,
     "The most common skin cancer.", "Book a dermatologist appointment soon."],
    ["Melanoma", "high", 0.05,
     "The most serious skin cancer.", "See a dermatologist urgently."],
    ["Actinic keratosis", "medium", 0.04,
     "A rough, sun-damaged patch.", "Show a dermatologist at a routine visit."],
    ["Vascular lesion", "low", 0.02,
     "A spot made of small blood vessels.", "No action unless it bleeds or changes."],
    ["Dermatofibroma", "low", 0.01,
     "A small, firm, harmless lump.", "Usually left alone unless it changes."],
  ].map(([name, risk, confidence, note, next_step]) =>
    ({ name, risk, confidence, note, next_step }));
  renderResult({ engine: "model", results: sample, quality_warnings: [],
    scanned_at: new Date().toISOString(),
    disclaimer: "SAMPLE DEMO DATA — illustrative numbers only, not analysed " +
      "from any photo and not a diagnosis." }, 0);
  setStatus("Sample demo result shown — illustrative only, not your photo.");
  document.getElementById("result").scrollIntoView(
    { behavior: reducedMotion ? "auto" : "smooth" });
});

document.getElementById("btn-print-report");
  rankedResult.hidden = data.engine !== "model";
  bars.hidden = data.engine !== "model";
  demoNotice.hidden = data.engine !== "demo";
  observationsPanel.hidden = data.engine !== "gemini";
  resultMeta.hidden = data.engine === "demo";
  printButton.hidden = data.engine === "demo";

  if (data.engine === "demo") {
    return;
  }

  if (data.engine === "gemini") {
    document.getElementById("observations-text").textContent =
      data.observations;
    resultMeta.textContent =
      "Scanned " + new Date(data.scanned_at).toLocaleString() +
      " - Gemini visual observations. " + data.disclaimer;
    return;
  }

  const top = data.results[0];
  document.getElementById("top-name").textContent = top.name;
  const risk = document.getElementById("top-risk");
  risk.textContent = top.risk.toUpperCase() + " RISK";
  risk.className = "risk " + top.risk;
  const confEl=document.getElementById("top-conf"); const target=top.confidence*100;
  if (reducedMotion) confEl.textContent=target.toFixed(1)+"% model score";
  else { const t0=performance.now(); const tick=(now)=>{const k=Math.min(1,(now-t0)/600); confEl.textContent=(target*k).toFixed(1)+"% model score"; if(k<1) requestAnimationFrame(tick);}; requestAnimationFrame(tick); }
  document.getElementById("top-note").textContent = top.note;

  // ABCDE note
  const abcdeNoteEl = document.getElementById("abcde-note");
  if (abcdeCount && abcdeCount > 0) {
    abcdeNoteEl.hidden = false;
    abcdeNoteEl.textContent = "You also reported " + abcdeCount + " ABCDE sign" + (abcdeCount > 1 ? "s" : "") +
      " — this strengthens the case for seeing a dermatologist.";
  } else {
    abcdeNoteEl.hidden = true;
    abcdeNoteEl.textContent = "";
  }

  document.getElementById("top-next").textContent = top.next_step;

  // Print thumbnail
  const printThumb = document.getElementById("print-thumb");
  if (printThumb && preview.src) {
    printThumb.src = preview.src;
  }

  bars.innerHTML = "";
  data.results.forEach((r, i) => {
    const row = document.createElement("div");
    row.className = "bar-row" + (i === 0 ? " top" : ""); row.style.setProperty("--i", i);
    const pct = (r.confidence * 100).toFixed(1) + "%";
    row.innerHTML =
      '<div class="bar-head"><span class="bar-name"></span>' +
      '<span class="pct"></span></div>' +
      '<div class="bar"><div class="bar-fill"></div></div>';
    row.querySelector(".bar-name").textContent = r.name;
    row.querySelector(".pct").textContent = pct;
    bars.appendChild(row);
    // animate on the next frame so the transition actually plays
    requestAnimationFrame(() =>
      requestAnimationFrame(() => {
        row.querySelector(".bar-fill").style.width = pct;
      }));
  });

  resultMeta.textContent =
    "Scanned " + new Date(data.scanned_at).toLocaleString() +
    " - engine: " + (data.engine === "model" ? "image classifier"
                                              : "demo (no model loaded)") +
    ". " + data.disclaimer;
}

document.getElementById("btn-print-report")
  .addEventListener("click", () => {
    window.print();
  });

document.getElementById("btn-reset")
  .addEventListener("click", () => {
    chosenFile = null;
    fileInput.value = "";
    if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; }
    preview.removeAttribute("src");
    preview.hidden = true;
    dzText.hidden = false;
    btnScan.disabled = true;
    setStatus("");
    document.getElementById("result").hidden = true;
    document.getElementById("result-empty").hidden = false;
    document.querySelectorAll(".abcde-cb").forEach(cb => cb.checked = false);
    document.getElementById("quality-warnings").hidden = true;
    document.getElementById("quality-warnings").innerHTML = "";
    document.getElementById("abcde-note").hidden = true;
    document.getElementById("abcde-note").textContent = "";
    dropzone.scrollIntoView({ behavior: "smooth" });
  });

/* ---------------- history + engine badge ---------------- */

async function loadHistory() {
  try {
    const res = await fetch("/api/history");
    const data = await res.json();
    const list = document.getElementById("history");
    const empty = document.getElementById("history-empty");
    list.innerHTML = "";
    empty.hidden = data.scans.length > 0;
    for (const s of data.scans) {
      const li = document.createElement("li");
      const left = document.createElement("span");
      left.textContent = s.top_name + " - " +
        (s.confidence * 100).toFixed(1) + "% model score (" +
        s.risk + " risk)";
      const when = document.createElement("span");
      when.className = "when";
      when.textContent = new Date(s.created_at).toLocaleString();
      li.append(left, when);
      list.appendChild(li);
    }
  } catch (err) { /* history is a convenience; fail quietly */ }
}

document.getElementById("btn-clear-history")
  .addEventListener("click", async () => {
    if (!confirm("Clear this browser's scan history?")) return;
    await fetch("/api/history", { method: "DELETE" });
    loadHistory();
  });

fetch("/health").then((r) => r.json()).then((h) => {
  const badge = document.getElementById("engine-badge");
  if (h.engine === "model") {
    badge.textContent = "Image model loaded (scores are not diagnoses)";
  } else if (h.gemini_available) {
    badge.textContent = "Gemini available - opt-in observations";
  } else {
    badge.textContent = h.model_configured
      ? "Configured image model unavailable"
      : "No image model configured";
    badge.classList.add("demo");
  }
}).catch(() => {
  document.getElementById("engine-badge").textContent = "engine status unknown";
});

loadHistory();
