const state = {
  files: [],
};

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const fileQueueWrap = document.getElementById("file-queue-wrap");
const fileQueueEl = document.getElementById("file-queue");
const fileCountLabel = document.getElementById("file-count-label");
const clearFilesBtn = document.getElementById("clear-files-btn");
const loadDemoBtn = document.getElementById("load-demo-btn");
const loadMultiSigBtn = document.getElementById("load-multisig-btn");
const analyzeBtn = document.getElementById("analyze-btn");
const analyzeSpinner = document.getElementById("analyze-spinner");
const errorBanner = document.getElementById("error-banner");
const healthPill = document.getElementById("health-pill");

const detectorConfInput = document.getElementById("detector-conf");
const detectorConfVal = document.getElementById("detector-conf-val");
const matchThresholdInput = document.getElementById("match-threshold");
const matchThresholdVal = document.getElementById("match-threshold-val");
const pdfDpiSelect = document.getElementById("pdf-dpi");
const comparisonModeSelect = document.getElementById("comparison-mode");
const allowFallbackCheckbox = document.getElementById("allow-fallback");
const apiBaseUrlInput = document.getElementById("api-base-url");

function getApiBase() {
  const raw = (apiBaseUrlInput?.value || "").trim().replace(/\/+$/, "");
  return raw;
}

function apiUrl(path) {
  const base = getApiBase();
  if (!base) return path;
  return path.startsWith("/") ? `${base}${path}` : `${base}/${path}`;
}

(function initApiBase() {
  const params = new URLSearchParams(window.location.search);
  const fromQuery = params.get("api");
  const saved = fromQuery || localStorage.getItem("sigmatch_api_base") || "";
  if (fromQuery) {
    localStorage.setItem("sigmatch_api_base", fromQuery.trim().replace(/\/+$/, ""));
  }
  if (apiBaseUrlInput) {
    apiBaseUrlInput.value = saved;
    apiBaseUrlInput.addEventListener("change", () => {
      const cleaned = getApiBase();
      if (cleaned) localStorage.setItem("sigmatch_api_base", cleaned);
      else localStorage.removeItem("sigmatch_api_base");
      checkHealth();
    });
  }
})();

const resultsSection = document.getElementById("results-section");
const summaryHeadline = document.getElementById("summary-headline");
const kpiGrid = document.getElementById("kpi-grid");
const groupsSection = document.getElementById("groups-section");
const comparisonsList = document.getElementById("comparisons-list");
const matrixContainer = document.getElementById("matrix-container");
const documentsInspector = document.getElementById("documents-inspector");
const opencvGrid = document.getElementById("opencv-grid");

const tabCountMatches = document.getElementById("tab-count-matches");
const tabCountPages = document.getElementById("tab-count-pages");
const tabCountOpencv = document.getElementById("tab-count-opencv");

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = String(text);
  return div.innerHTML;
}

function showError(msg) {
  if (!msg) {
    errorBanner.classList.add("hidden");
    errorBanner.textContent = "";
    return;
  }
  errorBanner.textContent = msg;
  errorBanner.classList.remove("hidden");
}

async function checkHealth() {
  try {
    const res = await fetch(apiUrl("/api/health"));
    if (!res.ok) throw new Error("Backend unreachable");
    const data = await res.json();
    const siameseTag = data.siamese_weights_trained ? "Siamese Ready" : "Pretrained Backbone";
    healthPill.textContent = `RT-DETR + ${siameseTag} (${data.device.toUpperCase()})`;
  } catch {
    healthPill.textContent = "Set Backend URL in Settings";
  }
}

function renderFileQueue() {
  fileQueueEl.innerHTML = "";
  if (state.files.length === 0) {
    fileQueueWrap.classList.add("hidden");
    analyzeBtn.disabled = true;
    return;
  }

  fileQueueWrap.classList.remove("hidden");
  fileCountLabel.textContent = `${state.files.length} document${state.files.length > 1 ? "s" : ""} ready`;
  analyzeBtn.disabled = state.files.length < 1;

  const isRefMode = comparisonModeSelect.value === "reference_first";

  state.files.forEach((file, idx) => {
    const ext = (file.name.split(".").pop() || "DOC").toUpperCase();
    const sizeKb = Math.max(1, Math.round(file.size / 1024));
    const li = document.createElement("li");
    li.className = "file-item";
    li.innerHTML = `
      <div class="file-meta">
        <span class="file-tag">${escapeHtml(ext)}</span>
        ${isRefMode && idx === 0 ? '<span class="file-ref-tag">REF</span>' : ""}
        <span class="file-name" title="${escapeHtml(file.name)}">${escapeHtml(file.name)}</span>
        <small class="muted">${sizeKb} KB</small>
      </div>
      <button type="button" class="icon-btn" title="Remove file" data-idx="${idx}">✕</button>
    `;
    li.querySelector("button").addEventListener("click", () => {
      state.files.splice(idx, 1);
      renderFileQueue();
    });
    fileQueueEl.appendChild(li);
  });
}

function addFiles(fileList) {
  showError("");
  const incoming = Array.from(fileList || []);
  for (const f of incoming) {
    if (state.files.length >= 10) {
      showError("Maximum 10 documents allowed per comparison batch.");
      break;
    }
    state.files.push(f);
  }
  renderFileQueue();
}

// Tab switching
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.remove("active");
      b.setAttribute("aria-selected", "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.add("hidden"));

    btn.classList.add("active");
    btn.setAttribute("aria-selected", "true");
    const target = document.getElementById(btn.dataset.tab);
    if (target) target.classList.remove("hidden");
  });
});

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener("change", (e) => {
  addFiles(e.target.files);
  fileInput.value = "";
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  addFiles(e.dataTransfer.files);
});

clearFilesBtn.addEventListener("click", () => {
  state.files = [];
  renderFileQueue();
  showError("");
});

comparisonModeSelect.addEventListener("change", renderFileQueue);

detectorConfInput.addEventListener("input", () => {
  detectorConfVal.textContent = Number(detectorConfInput.value).toFixed(2);
});

matchThresholdInput.addEventListener("input", () => {
  matchThresholdVal.textContent = `${matchThresholdInput.value}%`;
});

loadMultiSigBtn.addEventListener("click", async () => {
  showError("");
  loadMultiSigBtn.disabled = true;
  try {
    const res = await fetch(apiUrl("/api/demo-docs"));
    if (!res.ok) throw new Error("Failed to fetch demo document. Check Backend API URL in Advanced Settings.");
    const data = await res.json();
    const item = data.multi_sig_document;
    const fileRes = await fetch(apiUrl(item.url));
    const blob = await fileRes.blob();
    state.files = [new File([blob], item.name, { type: "application/pdf" })];
    comparisonModeSelect.value = "all_pairs";
    renderFileQueue();
  } catch (err) {
    showError(err.message || "Could not load multi-signature demo PDF.");
  } finally {
    loadMultiSigBtn.disabled = false;
  }
});

loadDemoBtn.addEventListener("click", async () => {
  showError("");
  loadDemoBtn.disabled = true;
  try {
    const res = await fetch(apiUrl("/api/demo-docs"));
    if (!res.ok) throw new Error("Failed to fetch demo documents list. Check Backend API URL in Advanced Settings.");
    const data = await res.json();
    const fetchedFiles = [];
    for (const item of data.documents) {
      const fileRes = await fetch(apiUrl(item.url));
      const blob = await fileRes.blob();
      fetchedFiles.push(new File([blob], item.name, { type: "application/pdf" }));
    }
    state.files = fetchedFiles;
    renderFileQueue();
  } catch (err) {
    showError(err.message || "Could not load demo PDFs.");
  } finally {
    loadDemoBtn.disabled = false;
  }
});

analyzeBtn.addEventListener("click", async () => {
  if (state.files.length < 1) {
    showError("Please upload at least 1 document.");
    return;
  }

  showError("");
  analyzeBtn.disabled = true;
  analyzeSpinner.classList.remove("hidden");
  analyzeBtn.querySelector(".btn-text").textContent = "Analyzing...";

  try {
    const formData = new FormData();
    state.files.forEach((f) => formData.append("files", f));
    formData.append("dpi", pdfDpiSelect.value);
    formData.append("detector_conf", detectorConfInput.value);
    formData.append("match_threshold", matchThresholdInput.value);
    formData.append("comparison_mode", comparisonModeSelect.value);
    formData.append("allow_fallback", allowFallbackCheckbox.checked ? "true" : "false");

    const res = await fetch(apiUrl("/api/analyze"), {
      method: "POST",
      body: formData,
    });

    const rawText = await res.text();
    let data;
    try {
      data = JSON.parse(rawText);
    } catch {
      if (res.status === 404 || !getApiBase()) {
        throw new Error(
          `Backend API endpoint returned HTTP ${res.status} (not JSON). Deploy the Docker backend and set its HTTPS URL under Advanced Settings → Backend API URL.`
        );
      }
      throw new Error(`Unexpected server response (HTTP ${res.status}): ${rawText.slice(0, 120)}`);
    }

    if (!res.ok) {
      throw new Error(data.detail || `Analysis request failed (HTTP ${res.status}).`);
    }

    renderResults(data);
    resultsSection.classList.remove("hidden");
    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    showError(err.message || "An unexpected error occurred during analysis.");
  } finally {
    analyzeBtn.disabled = state.files.length < 1;
    analyzeSpinner.classList.add("hidden");
    analyzeBtn.querySelector(".btn-text").textContent = "Compare Signatures";
  }
});

function renderResults(data) {
  const { summary, signer_groups, documents, signatures, comparisons, similarity_matrix } = data;
  const sigById = Object.fromEntries(signatures.map((s) => [s.sig_id, s]));

  // Plain-English Headline
  if (summary.total_signatures_detected < 2) {
    summaryHeadline.textContent = `Detected ${summary.total_signatures_detected} signature across ${summary.total_documents} document(s). At least 2 signatures are required to compute a comparison score.`;
  } else {
    summaryHeadline.textContent = `Detected ${summary.total_signatures_detected} signatures across ${summary.total_documents} document(s) — clustered into ${summary.estimated_unique_signers} distinct signer group(s) with ${summary.matches_found} matching pair(s).`;
  }

  // 1. KPIs
  kpiGrid.innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Signatures Found</div>
      <div class="kpi-value">${summary.total_signatures_detected}</div>
      <div class="kpi-sub">Across ${summary.total_documents} doc(s)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Unique Signers</div>
      <div class="kpi-value">${summary.estimated_unique_signers}</div>
      <div class="kpi-sub">Grouped @ ≥${data.config.match_threshold}%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Pairs Compared</div>
      <div class="kpi-value">${summary.total_pairs_evaluated}</div>
      <div class="kpi-sub">${summary.matches_found} match · ${summary.reviews_needed} review</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Top Match Score</div>
      <div class="kpi-value">${summary.highest_score !== null ? summary.highest_score.toFixed(1) + "%" : "N/A"}</div>
      <div class="kpi-sub">Zero-DB Siamese Score</div>
    </div>
  `;

  // 2. Signer Groups
  if (signer_groups && signer_groups.length > 0) {
    const cardsHtml = signer_groups
      .map((grp) => {
        const thumbs = grp.signature_ids
          .map((id) => {
            const s = sigById[id];
            return `
              <div class="group-thumb-item">
                <img src="${s.raw_crop_url}" alt="${escapeHtml(s.sig_id)}" />
                <span>D${s.doc_index + 1} · P${s.page_index}#${s.sig_index_in_doc}</span>
              </div>
            `;
          })
          .join("");
        return `
          <div class="group-card">
            <div class="group-header">
              <span>${escapeHtml(grp.group_label)}</span>
              <span class="pill">${grp.count} sig${grp.count === 1 ? "" : "s"}</span>
            </div>
            <div class="group-thumbs">${thumbs}</div>
          </div>
        `;
      })
      .join("");

    groupsSection.innerHTML = `
      <div class="groups-title">Detected Signer Clusters (Same Person vs. Different Person)</div>
      <div class="groups-grid">${cardsHtml}</div>
    `;
  } else {
    groupsSection.innerHTML = "";
  }

  // Update tab counters
  tabCountMatches.textContent = comparisons.length;
  tabCountPages.textContent = documents.reduce((acc, d) => acc + d.pages.length, 0);
  tabCountOpencv.textContent = signatures.length;

  // 3. Pairwise Comparisons
  comparisonsList.innerHTML = "";
  if (comparisons.length === 0) {
    comparisonsList.innerHTML = `
      <p class="muted">No signature pairs to compare. Upload a document with at least 2 signatures, or upload 2+ documents.</p>
    `;
  } else {
    comparisons.forEach((pair) => {
      const sigA = sigById[pair.sig_a_id];
      const sigB = sigById[pair.sig_b_id];
      const scoreColor =
        pair.verdict === "MATCH"
          ? "var(--green)"
          : pair.verdict === "REVIEW"
          ? "var(--amber)"
          : "var(--red)";

      const card = document.createElement("div");
      card.className = "pair-card";
      card.innerHTML = `
        <div class="pair-sig">
          <img src="${sigA.raw_crop_url}" alt="Signature ${escapeHtml(sigA.sig_id)}" />
          <div class="pair-sig-info">
            <strong>Doc ${sigA.doc_index + 1}: ${escapeHtml(sigA.doc_name)}</strong>
            <small>Page ${sigA.page_index} · Signature #${sigA.sig_index_in_doc}</small>
            <small>RT-DETR: ${sigA.detection_method === "rtdetr" ? sigA.detector_confidence + "%" : "Fallback"}</small>
          </div>
        </div>

        <div class="pair-score-box">
          <div class="score-number" style="color:${scoreColor}">${pair.match_score.toFixed(1)}%</div>
          <div class="verdict-row">
            <span class="verdict-badge verdict-${pair.verdict}">${pair.verdict}</span>
            <span class="scope-badge">${pair.same_document ? "Same Doc" : "Cross-Doc"}</span>
          </div>
          <div class="pair-metrics">
            Cosine: ${pair.cosine_similarity.toFixed(3)} · L2 Dist: ${pair.euclidean_distance.toFixed(3)}
          </div>
        </div>

        <div class="pair-sig">
          <img src="${sigB.raw_crop_url}" alt="Signature ${escapeHtml(sigB.sig_id)}" />
          <div class="pair-sig-info">
            <strong>Doc ${sigB.doc_index + 1}: ${escapeHtml(sigB.doc_name)}</strong>
            <small>Page ${sigB.page_index} · Signature #${sigB.sig_index_in_doc}</small>
            <small>RT-DETR: ${sigB.detection_method === "rtdetr" ? sigB.detector_confidence + "%" : "Fallback"}</small>
          </div>
        </div>
      `;
      comparisonsList.appendChild(card);
    });
  }

  // 4. Documents Inspector (PyMuPDF + YOLO)
  documentsInspector.innerHTML = "";
  documents.forEach((doc) => {
    const docCard = document.createElement("div");
    docCard.className = "doc-preview-card";
    const pagesHtml = doc.pages
      .map(
        (p) => `
        <div>
          <img class="page-preview-img" src="${p.annotated_preview_url}" alt="Annotated page ${p.page_index} of ${escapeHtml(doc.doc_name)}" />
          <div class="page-caption">
            Page ${p.page_index} (${p.width_px}×${p.height_px}px) · ${p.detections_count} signature${p.detections_count === 1 ? "" : "s"} detected
          </div>
        </div>
      `
      )
      .join("");

    docCard.innerHTML = `
      <div class="doc-preview-head">
        <strong>Doc #${doc.doc_index + 1}: ${escapeHtml(doc.doc_name)}</strong>
        <span class="pill">${doc.signatures_found} sigs · ${doc.page_count} pg</span>
      </div>
      ${pagesHtml}
    `;
    documentsInspector.appendChild(docCard);
  });

  // 5. OpenCV Preprocessing Breakdown
  opencvGrid.innerHTML = "";
  if (signatures.length === 0) {
    opencvGrid.innerHTML = `<p class="muted">No signatures were extracted.</p>`;
  } else {
    signatures.forEach((sig) => {
      const card = document.createElement("div");
      card.className = "opencv-card";
      card.innerHTML = `
        <div class="opencv-card-head">
          <strong>D${sig.doc_index + 1}-P${sig.page_index}#${sig.sig_index_in_doc} (${escapeHtml(sig.doc_name)})</strong>
          <span class="pill">${sig.detection_method === "rtdetr" ? "RT-DETR " + sig.detector_confidence + "%" : "Fallback"}</span>
        </div>
        <div class="opencv-stages">
          <div class="opencv-stage">
            <img src="${sig.raw_crop_url}" alt="Raw crop" />
            <span>1. Raw Crop</span>
          </div>
          <div class="opencv-stage">
            <img src="${sig.binary_ink_url}" alt="Binary ink" />
            <span>2. Otsu Ink</span>
          </div>
          <div class="opencv-stage">
            <img src="${sig.siamese_canvas_url}" alt="Normalized 224x224" />
            <span>3. 224×224 Input</span>
          </div>
        </div>
        <div class="metrics-row">
          <span class="metric-chip">Aspect: ${sig.metrics.aspect_ratio}</span>
          <span class="metric-chip">Ink: ${sig.metrics.ink_density_pct}%</span>
          <span class="metric-chip">Components: ${sig.metrics.connected_components}</span>
          <span class="metric-chip">Stroke: ${sig.metrics.avg_stroke_width_px}px</span>
        </div>
      `;
      opencvGrid.appendChild(card);
    });
  }

  // 6. Similarity Matrix
  if (similarity_matrix.labels.length >= 2) {
    let tableHtml = `<table class="matrix-table"><thead><tr><th>Signature</th>`;
    similarity_matrix.labels.forEach((lbl) => {
      tableHtml += `<th>${escapeHtml(lbl)}</th>`;
    });
    tableHtml += `</tr></thead><tbody>`;

    similarity_matrix.scores.forEach((row, rIdx) => {
      tableHtml += `<tr><th>${escapeHtml(similarity_matrix.labels[rIdx])}</th>`;
      row.forEach((val, cIdx) => {
        let bg = "#fef2f2";
        if (rIdx === cIdx) bg = "#e2e8f0";
        else if (val >= data.config.match_threshold) bg = "#d1fae5";
        else if (val >= data.config.review_threshold) bg = "#fef3c7";
        tableHtml += `<td style="background:${bg};font-weight:${rIdx === cIdx ? 700 : 600}">${val.toFixed(1)}%</td>`;
      });
      tableHtml += `</tr>`;
    });
    tableHtml += `</tbody></table>`;
    matrixContainer.innerHTML = tableHtml;
  } else {
    matrixContainer.innerHTML = `<p class="muted">At least 2 signatures are needed to build a similarity matrix.</p>`;
  }
}

checkHealth();
