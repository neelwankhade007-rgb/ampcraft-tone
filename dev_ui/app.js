const modeSongBtn = document.getElementById("mode-song-btn");
const modeManualBtn = document.getElementById("mode-manual-btn");
const songInputs = document.getElementById("song-inputs");
const manualInputs = document.getElementById("manual-inputs");
const songPills = document.getElementById("song-pills");
const manualPills = document.getElementById("manual-pills");

const songInput = document.getElementById("song-input");
const artistInput = document.getElementById("artist-input");
const gearInput = document.getElementById("gear-input");
const queryInput = document.getElementById("query-input");

const useWebCheckbox = document.getElementById("use-web-checkbox");
const useYoutubeCheckbox = document.getElementById("use-youtube-checkbox");
const useYoutubeLabel = document.getElementById("use-youtube-label");
const topKSelect = document.getElementById("top-k-select");
const btnRetrieve = document.getElementById("btn-retrieve");
const btnResearch = document.getElementById("btn-research");
const loadingBar = document.getElementById("loading-bar");
const loadingText = document.getElementById("loading-text");
const errorBanner = document.getElementById("error-banner");

const statVector = document.getElementById("stat-vector");
const statKeyword = document.getElementById("stat-keyword");
const tracePanel = document.getElementById("trace-panel");
const traceMeta = document.getElementById("trace-meta");
const traceBody = document.getElementById("trace-body");
const extractionMeta = document.getElementById("extraction-meta");
const extractionBody = document.getElementById("extraction-body");
const chunksMeta = document.getElementById("chunks-meta");
const chunksBody = document.getElementById("chunks-body");

let currentMode = "song";

function setMode(mode) {
  currentMode = mode;
  const isSong = mode === "song";
  modeSongBtn.classList.toggle("active", isSong);
  modeManualBtn.classList.toggle("active", !isSong);

  songInputs.classList.toggle("hidden", !isSong);
  songPills.classList.toggle("hidden", !isSong);
  manualInputs.classList.toggle("hidden", isSong);
  manualPills.classList.toggle("hidden", isSong);

  useWebCheckbox.checked = isSong;
  useYoutubeLabel.classList.toggle("hidden", !isSong);
  useYoutubeCheckbox.checked = isSong;
  errorBanner.classList.add("hidden");
}

function updateStats(stats) {
  if (!stats) return;
  statVector.textContent = stats.vector_count ?? "—";
  statKeyword.textContent = stats.keyword_count ?? "—";
}

function setLoading(isLoading, message = "Running query...") {
  btnRetrieve.disabled = isLoading;
  btnResearch.disabled = isLoading;
  if (isLoading) {
    loadingText.textContent = message;
    loadingBar.classList.remove("hidden");
    errorBanner.classList.add("hidden");
  } else {
    loadingBar.classList.add("hidden");
  }
}

function showError(message) {
  errorBanner.textContent = message;
  errorBanner.classList.remove("hidden");
}

function makeBadge(label, value) {
  const span = document.createElement("span");
  span.className = "badge";
  const labelNode = document.createTextNode(`${label}: `);
  const strong = document.createElement("strong");
  strong.textContent = value === null || value === undefined || value === "" ? "—" : String(value);
  span.appendChild(labelNode);
  span.appendChild(strong);
  return span;
}

function fmtScore(val) {
  if (val === null || val === undefined) return "None";
  return Number(val).toFixed(4);
}

function renderTrace(trace) {
  if (!trace || (!trace.queries_run?.length && !trace.urls_found?.length && !trace.youtube_videos_found?.length)) {
    tracePanel.classList.add("hidden");
    return;
  }

  tracePanel.classList.remove("hidden");
  const found = (trace.urls_found || []).length;
  const loaded = (trace.urls_loaded || []).length;
  const skipped = (trace.urls_skipped || []).length;
  const ytFound = (trace.youtube_videos_found || []).length;
  const ytLoaded = (trace.youtube_docs_loaded || []).length;
  const chunks = trace.chunks_ingested || 0;
  traceMeta.textContent = `found=${found} | loaded=${loaded} | skipped=${skipped} | yt_found=${ytFound} | yt_loaded=${ytLoaded} | chunks=${chunks}`;

  traceBody.innerHTML = "";

  if (trace.queries_run && trace.queries_run.length) {
    const qBlock = document.createElement("div");
    const qLabel = document.createElement("div");
    qLabel.className = "trace-section-label";
    qLabel.textContent = "Queries Executed";
    qBlock.appendChild(qLabel);

    const ul = document.createElement("ul");
    ul.className = "trace-list";
    for (const q of trace.queries_run) {
      const li = document.createElement("li");
      li.textContent = q;
      ul.appendChild(li);
    }
    qBlock.appendChild(ul);
    traceBody.appendChild(qBlock);
  }

  if (trace.urls_loaded && trace.urls_loaded.length) {
    const lBlock = document.createElement("div");
    const lLabel = document.createElement("div");
    lLabel.className = "trace-section-label";
    lLabel.textContent = "Loaded URLs";
    lBlock.appendChild(lLabel);

    const ul = document.createElement("ul");
    ul.className = "trace-list";
    for (const url of trace.urls_loaded) {
      const li = document.createElement("li");
      const a = document.createElement("a");
      a.className = "trace-link";
      a.href = url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = url;
      li.appendChild(a);
      ul.appendChild(li);
    }
    lBlock.appendChild(ul);
    traceBody.appendChild(lBlock);
  }

  if (trace.urls_skipped && trace.urls_skipped.length) {
    const sBlock = document.createElement("div");
    const sLabel = document.createElement("div");
    sLabel.className = "trace-section-label";
    sLabel.textContent = "Skipped URLs";
    sBlock.appendChild(sLabel);

    const ul = document.createElement("ul");
    ul.className = "trace-list";
    for (const item of trace.urls_skipped) {
      const li = document.createElement("li");
      li.className = "trace-skipped";
      li.textContent = `${item.url} (${item.reason || "skipped"})`;
      ul.appendChild(li);
    }
    sBlock.appendChild(ul);
    traceBody.appendChild(sBlock);
  }

  if (trace.youtube_videos_found && trace.youtube_videos_found.length) {
    const ytBlock = document.createElement("div");
    const ytLabel = document.createElement("div");
    ytLabel.className = "trace-section-label";
    ytLabel.textContent = "YouTube Videos Found";
    ytBlock.appendChild(ytLabel);

    const ul = document.createElement("ul");
    ul.className = "trace-list";
    for (const video of trace.youtube_videos_found) {
      const li = document.createElement("li");
      const a = document.createElement("a");
      a.className = "trace-link";
      a.href = video.url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = `${video.title} (${video.channel})`;
      li.appendChild(a);
      ul.appendChild(li);
    }
    ytBlock.appendChild(ul);
    traceBody.appendChild(ytBlock);
  }

  if (trace.youtube_docs_loaded && trace.youtube_docs_loaded.length) {
    const ytLoadedBlock = document.createElement("div");
    const ytLoadedLabel = document.createElement("div");
    ytLoadedLabel.className = "trace-section-label";
    ytLoadedLabel.textContent = "YouTube Transcripts Loaded";
    ytLoadedBlock.appendChild(ytLoadedLabel);

    const ul = document.createElement("ul");
    ul.className = "trace-list";
    for (const url of trace.youtube_docs_loaded) {
      const li = document.createElement("li");
      const a = document.createElement("a");
      a.className = "trace-link";
      a.href = url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = url;
      li.appendChild(a);
      ul.appendChild(li);
    }
    ytLoadedBlock.appendChild(ul);
    traceBody.appendChild(ytLoadedBlock);
  }

  if (trace.description_links && trace.description_links.length) {
    const linksBlock = document.createElement("div");
    const linksLabel = document.createElement("div");
    linksLabel.className = "trace-section-label";
    linksLabel.textContent = "Preset / Description Links";
    linksBlock.appendChild(linksLabel);

    const ul = document.createElement("ul");
    ul.className = "trace-list";
    for (const link of trace.description_links) {
      const li = document.createElement("li");
      const a = document.createElement("a");
      a.className = "trace-link";
      a.href = link;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = link;
      li.appendChild(a);
      ul.appendChild(li);
    }
    linksBlock.appendChild(ul);
    traceBody.appendChild(linksBlock);
  }
}

function renderChunks(chunks) {
  chunksBody.innerHTML = "";
  chunksMeta.textContent = `${chunks.length} chunk(s)`;

  if (!chunks.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "No matching chunks retrieved.";
    chunksBody.appendChild(empty);
    return;
  }

  for (const ch of chunks) {
    const card = document.createElement("div");
    card.className = "card";

    const top = document.createElement("div");
    top.className = "chunk-top";

    const rankTag = document.createElement("span");
    rankTag.className = "rank-tag";
    rankTag.textContent = `#${ch.rank}`;
    top.appendChild(rankTag);

    const scores = document.createElement("div");
    scores.className = "badges-row";
    scores.appendChild(makeBadge("combined", fmtScore(ch.combined_score)));
    scores.appendChild(makeBadge("semantic", fmtScore(ch.semantic_score)));
    scores.appendChild(makeBadge("keyword", fmtScore(ch.keyword_score)));
    top.appendChild(scores);

    card.appendChild(top);

    const metaRow = document.createElement("div");
    metaRow.className = "badges-row";
    metaRow.appendChild(makeBadge("format", ch.document_format));
    metaRow.appendChild(makeBadge("page", ch.page_number));
    metaRow.appendChild(makeBadge("table_id", ch.table_id));
    metaRow.appendChild(makeBadge("source", ch.source_uri || ch.title));
    card.appendChild(metaRow);

    const isMarkdownTable = ch.text.includes("|") && ch.text.includes("---");
    if (isMarkdownTable) {
      const pre = document.createElement("pre");
      pre.className = "chunk-table";
      pre.textContent = ch.text;
      card.appendChild(pre);
    } else {
      const p = document.createElement("p");
      p.className = "chunk-text";
      p.textContent = ch.text;
      card.appendChild(p);
    }

    chunksBody.appendChild(card);
  }
}

function renderExtraction(extraction, webDocsIngested, youtubeDocsIngested) {
  extractionBody.innerHTML = "";

  if (!extraction) {
    extractionMeta.textContent = "";
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "Retrieve Only mode — click Run Research (Groq) to extract grounded claims.";
    extractionBody.appendChild(empty);
    return;
  }

  const claimCount = (extraction.claims || []).length;
  const parts = [`${claimCount} claim(s)`];
  if (webDocsIngested > 0) parts.push(`web_docs=${webDocsIngested}`);
  if (youtubeDocsIngested > 0) parts.push(`yt_docs=${youtubeDocsIngested}`);
  extractionMeta.textContent = parts.join(" | ");

  const statusRow = document.createElement("div");
  statusRow.className = "status-row";

  const pill = document.createElement("span");
  const isSupported = extraction.status === "supported" && extraction.established;
  pill.className = `status-pill ${isSupported ? "status-supported" : "status-unsupported"}`;
  pill.textContent = (extraction.status || "unsupported").toUpperCase();
  statusRow.appendChild(pill);

  if (extraction.model) {
    statusRow.appendChild(makeBadge("model", extraction.model));
  }
  extractionBody.appendChild(statusRow);

  if (extraction.summary) {
    const summaryBox = document.createElement("div");
    summaryBox.className = "summary-box";
    summaryBox.textContent = extraction.summary;
    extractionBody.appendChild(summaryBox);
  }

  if (!claimCount) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "No verified claims extracted from the retrieved evidence.";
    extractionBody.appendChild(empty);
    return;
  }

  for (const claim of extraction.claims) {
    const card = document.createElement("div");
    card.className = "card";

    const triple = document.createElement("div");
    triple.className = "claim-triple";

    const subj = document.createElement("span");
    subj.textContent = claim.subject;
    const attr = document.createElement("span");
    attr.className = "claim-attr";
    attr.textContent = `→ ${claim.attribute} =`;
    const val = document.createElement("span");
    val.textContent = String(claim.value ?? "null");

    triple.appendChild(subj);
    triple.appendChild(attr);
    triple.appendChild(val);
    card.appendChild(triple);

    const ref = (claim.references && claim.references[0]) || null;
    if (ref && ref.evidence_text) {
      const quote = document.createElement("div");
      quote.className = "quote-box";
      quote.textContent = ref.evidence_text;
      card.appendChild(quote);
    }

    const ctx = claim.context || {};
    const citations = document.createElement("div");
    citations.className = "badges-row";
    citations.appendChild(makeBadge("page", ctx.page_number));
    citations.appendChild(makeBadge("table_id", ctx.table_id));
    citations.appendChild(makeBadge("source", ctx.source_uri));
    if (ref) {
      citations.appendChild(makeBadge("chunk_id", ref.chunk_id.slice(0, 12)));
    }
    card.appendChild(citations);

    extractionBody.appendChild(card);
  }
}

function buildPayload(includeWebFlags = false) {
  const payload = {
    mode: currentMode,
    top_k: Number(topKSelect.value),
  };

  if (currentMode === "song") {
    const song = songInput.value.trim();
    if (!song) {
      showError("Please enter a song name first.");
      return null;
    }
    payload.song = song;
    payload.artist = artistInput.value.trim();
    payload.target_gear = gearInput.value.trim();
  } else {
    const query = queryInput.value.trim();
    if (!query) {
      showError("Please enter a query first.");
      return null;
    }
    payload.query = query;
  }

  if (includeWebFlags) {
    payload.use_web = useWebCheckbox.checked;
    payload.max_web_docs = 3;
    if (currentMode === "song") {
      payload.use_youtube = useYoutubeCheckbox.checked;
      payload.max_youtube_docs = 2;
    }
  }
  return payload;
}

async function runRetrieveOnly() {
  const payload = buildPayload(false);
  if (!payload) return;

  setLoading(true, "Running Hybrid RRF retrieval...");
  try {
    const res = await fetch("/api/retrieve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `HTTP ${res.status}`);
    }
    updateStats(data.stats);
    renderTrace(data.trace);
    renderExtraction(null, 0);
    renderChunks(data.chunks || []);
  } catch (err) {
    showError(`Retrieve failed: ${err.message}`);
  } finally {
    setLoading(false);
  }
}

async function runResearch() {
  const payload = buildPayload(true);
  if (!payload) return;

  setLoading(
    true,
    payload.use_web
      ? "Planning queries, searching web, indexing chunks, and extracting with Groq..."
      : "Retrieving chunks and extracting claims with Groq..."
  );

  try {
    const res = await fetch("/api/research", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `HTTP ${res.status}`);
    }
    updateStats(data.stats);
    renderTrace(data.trace);
    renderExtraction(data.extraction, data.web_docs_ingested || 0, data.youtube_docs_ingested || 0);
    renderChunks(data.chunks || []);
  } catch (err) {
    showError(`Research failed: ${err.message}`);
  } finally {
    setLoading(false);
  }
}

async function fetchInitialStats() {
  try {
    const res = await fetch("/api/stats");
    if (res.ok) {
      updateStats(await res.json());
    }
  } catch {
    // Ignore transient startup error
  }
}

modeSongBtn.addEventListener("click", () => setMode("song"));
modeManualBtn.addEventListener("click", () => setMode("manual"));

btnRetrieve.addEventListener("click", runRetrieveOnly);
btnResearch.addEventListener("click", runResearch);

[queryInput, songInput, artistInput, gearInput].forEach((input) => {
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      runRetrieveOnly();
    }
  });
});

document.querySelectorAll(".song-pill").forEach((pill) => {
  pill.addEventListener("click", () => {
    setMode("song");
    songInput.value = pill.dataset.song || "";
    artistInput.value = pill.dataset.artist || "";
    gearInput.value = pill.dataset.gear || "";
    songInput.focus();
  });
});

document.querySelectorAll(".manual-pill").forEach((pill) => {
  pill.addEventListener("click", () => {
    setMode("manual");
    queryInput.value = pill.dataset.query || "";
    queryInput.focus();
  });
});

setMode("song");
fetchInitialStats();
