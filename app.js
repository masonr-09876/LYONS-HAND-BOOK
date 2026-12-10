/* USD 405 Lyons Handbook AI — Client-side RAG + Optional LLM API */

(() => {
  "use strict";

  const STOP_WORDS = new Set([
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall", "should",
    "can", "could", "may", "might", "must", "this", "that", "these", "those",
    "it", "its", "they", "their", "them", "he", "she", "his", "her", "we", "our",
    "you", "your", "as", "if", "not", "no", "nor", "any", "all", "each", "other",
    "than", "such", "also", "only", "up", "out", "into", "over", "under", "what",
    "when", "where", "who", "whom", "which", "why", "how", "about", "allowed",
    "rule", "rules", "policy", "say", "says", "school", "student", "students",
    "lyons", "usd", "405", "handbook", "does", "get", "need"
  ]);

  const SYNONYMS = {
    phone: ["electronic", "devices", "personal", "cell", "telephone"],
    phones: ["electronic", "devices", "personal", "cell", "telephone"],
    cell: ["electronic", "devices", "personal", "phones"],
    cellphone: ["electronic", "devices", "personal", "cell", "phones"],
    airpods: ["headphones", "buds", "electronic", "devices"],
    earbuds: ["headphones", "electronic", "devices"],
    headphones: ["electronic", "devices", "air", "buds"],
    smartwatch: ["smart", "watches", "electronic", "devices"],
    watch: ["watches", "electronic", "devices"],
    dress: ["dress", "code", "clothing", "appearance"],
    clothes: ["dress", "code", "clothing", "garments"],
    clothing: ["dress", "code", "undergarments"],
    hat: ["hats", "headwear", "hoods", "dress"],
    hats: ["headwear", "hoods", "dress"],
    hood: ["hoods", "headwear", "hats"],
    hoodie: ["hoods", "headwear", "hats", "dress"],
    shorts: ["skirts", "dresses", "inseam", "thigh", "dress"],
    skirt: ["skirts", "dresses", "inseam", "thigh"],
    leggings: ["pants", "jeans", "tights", "dress"],
    shirt: ["tops", "shirts", "strapless", "strap"],
    shoes: ["shoes", "dress"],
    absent: ["attendance", "absences", "excused", "unexcused", "truancy"],
    absence: ["attendance", "absences", "excused", "unexcused"],
    absences: ["attendance", "excused", "unexcused"],
    sick: ["illness", "fever", "attendance", "exclusion", "nurse"],
    tardy: ["tardies", "arrival", "attendance", "late"],
    tardies: ["tardy", "arrival", "attendance"],
    late: ["tardy", "tardies", "arrival"],
    grade: ["grading", "scale", "cards", "classification", "honor"],
    grades: ["grading", "scale", "cards", "honor"],
    gpa: ["grading", "scale", "points", "honor", "valedictorian"],
    fail: ["failing", "incomplete", "credit", "repeat"],
    sports: ["athletics", "athletic", "eligibility", "kshsaa", "physical"],
    sport: ["athletics", "athletic", "eligibility", "dual"],
    athletic: ["athletics", "eligibility", "lettering", "training"],
    eligible: ["eligibility", "extracurricular", "academic", "kshsaa"],
    snow: ["inclement", "weather", "closing", "dismissal"],
    weather: ["inclement", "dismissal", "closing", "announcement"],
    bus: ["bus", "routes", "transportation", "activity", "trips"],
    car: ["vehicle", "vehicles", "driving", "parking"],
    drive: ["vehicle", "vehicles", "driving", "parking"],
    parking: ["vehicles", "vehicle"],
    bully: ["bullying", "harassment", "hazing", "intimidation", "menacing"],
    bullying: ["hazing", "harassment", "intimidation", "menacing"],
    fight: ["fighting", "assault", "suspension", "discipline"],
    vape: ["tobacco", "nicotine", "electronic", "cigarettes", "drugs"],
    vaping: ["tobacco", "nicotine", "drugs"],
    drugs: ["alcoholic", "beverages", "drug", "testing"],
    medicine: ["medications", "prescription", "otc", "inhaler"],
    meds: ["medications", "prescription", "supervision"],
    dance: ["dances", "high", "middle"],
    dances: ["dance", "high", "middle"],
    prom: ["dances", "high"],
    lunch: ["cafeteria", "food", "snacks", "fmnv"],
    homework: ["academic", "incomplete", "grading", "saturday"],
    graduate: ["graduation", "credits", "requirements", "classification"],
    graduation: ["credits", "requirements", "valedictorian", "exercises"]
  };

  function tokenize(text, dropStop = true) {
    const raw = (text || "").toLowerCase().match(/[a-z0-9]+/g) || [];
    if (!dropStop) return raw;
    return raw.filter((w) => w.length > 1 && !STOP_WORDS.has(w));
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatPageLabel(item) {
    if (item.printedPage != null) {
      return `Handbook p. ${item.printedPage} (PDF p. ${item.pdfPage})`;
    }
    return `PDF p. ${item.pdfPage}`;
  }

  function formatShortCite(item) {
    if (item.printedPage != null) {
      return `p. ${item.printedPage}`;
    }
    return `PDF p. ${item.pdfPage}`;
  }

  class HandbookRAG {
    constructor(data) {
      this.loadData(data);
    }

    loadData(data) {
      this.data = data;
      this.chunks = data.chunks || [];
      this.pages = data.pages || [];
      this.sections = data.sections || [];
      this.pageMap = new Map(this.pages.map((p) => [p.pdfPage, p]));
      this.buildIndex();
    }

    buildIndex() {
      const N = this.chunks.length || 1;
      const df = new Map();
      let totalLen = 0;

      this.indexedChunks = this.chunks.map((chunk) => {
        const bodyTokens = tokenize(chunk.text, true);
        const titleTokens = tokenize(chunk.section || "", true);
        const tf = new Map();
        for (const t of bodyTokens) {
          tf.set(t, (tf.get(t) || 0) + 1);
        }
        for (const t of titleTokens) {
          tf.set(t, (tf.get(t) || 0) + 2.5);
        }
        const docLen = bodyTokens.length + titleTokens.length;
        totalLen += docLen;
        for (const t of tf.keys()) {
          df.set(t, (df.get(t) || 0) + 1);
        }
        return {
          chunk,
          tf,
          docLen: Math.max(1, docLen),
          lowerText: (chunk.text || "").toLowerCase(),
          lowerSection: (chunk.section || "").toLowerCase()
        };
      });

      this.avgDocLen = totalLen / N;
      this.idf = new Map();
      for (const [term, count] of df.entries()) {
        this.idf.set(term, Math.log(1 + (N - count + 0.5) / (count + 0.5)));
      }
    }

    expandQuery(query) {
      const baseTerms = tokenize(query, true);
      const rawTerms = tokenize(query, false);
      const queryWords = baseTerms.length ? baseTerms : rawTerms;
      const expanded = new Map();

      for (const t of queryWords) {
        expanded.set(t, Math.max(expanded.get(t) || 0, 1.0));
        if (t.endsWith("s") && t.length > 4) {
          const singular = t.slice(0, -1);
          expanded.set(singular, Math.max(expanded.get(singular) || 0, 0.75));
        } else if (t.length > 3) {
          expanded.set(t + "s", Math.max(expanded.get(t + "s") || 0, 0.75));
        }
        if (SYNONYMS[t]) {
          for (const syn of SYNONYMS[t]) {
            expanded.set(syn, Math.max(expanded.get(syn) || 0, 0.7));
          }
        }
      }
      return { queryWords, expanded };
    }

    search(query, topK = 5) {
      const cleanQuery = (query || "").trim().toLowerCase();
      if (!cleanQuery) return [];

      const { queryWords, expanded } = this.expandQuery(cleanQuery);
      const k1 = 1.4;
      const b = 0.75;
      const results = [];

      for (const entry of this.indexedChunks) {
        let score = 0;
        let matchedTerms = 0;

        for (const [term, weight] of expanded.entries()) {
          const freq = entry.tf.get(term) || 0;
          if (freq <= 0) continue;
          const idf = this.idf.get(term) || 0.5;
          const denom = freq + k1 * (1 - b + (b * entry.docLen) / this.avgDocLen);
          score += weight * idf * ((freq * (k1 + 1)) / denom);
          if (weight >= 0.99) matchedTerms += 1;
        }

        if (cleanQuery.length >= 4 && entry.lowerText.includes(cleanQuery)) {
          score += 5.5;
        }
        let headingMatches = 0;
        for (const w of queryWords) {
          if (w.length >= 3 && entry.lowerSection.includes(w)) {
            score += 2.6;
            headingMatches += 1;
          }
        }
        if (headingMatches > 0 && entry.lowerSection && entry.lowerText.startsWith(entry.lowerSection)) {
          score += 3.5;
        }
        if (queryWords.length > 1 && matchedTerms > 1) {
          score *= 1 + 0.15 * matchedTerms;
        }

        if (score > 0.15) {
          results.push({ chunk: entry.chunk, score, matchedTerms });
        }
      }

      results.sort((a, b) => b.score - a.score);
      return results.slice(0, topK);
    }

    buildGroundedAnswer(query, hits) {
      if (!hits.length) {
        return {
          paragraphs: [
            `I couldn't find a close match for "${query}" in the extracted handbook sections. Try searching with specific keywords in the Handbook Reader panel (e.g., "dress code", "cell phone", "tardy", "eligibility", "grading scale") or switching to the Contents tab.`
          ],
          bullets: [],
          citations: []
        };
      }

      const { expanded } = this.expandQuery(query);
      const primary = hits[0].chunk;
      const topScore = hits[0].score;
      const strongHits = hits.filter((h, idx) => idx === 0 || h.score >= topScore * 0.55).slice(0, 3);

      const scoredLines = [];
      const seenLine = new Set();

      for (const hit of strongHits) {
        const c = hit.chunk;
        const blocks = c.text.split(/\n+/);
        for (const block of blocks) {
          const trimmed = block.trim();
          if (!trimmed || trimmed === c.section || trimmed.length < 25) continue;

          const parts = /^[•●○\-]|\d+\./.test(trimmed)
            ? [trimmed]
            : trimmed.split(/(?<=[.!?])\s+(?=[A-Z0-9•●])/);

          for (const part of parts) {
            const s = part.trim();
            if (s.length < 24) continue;
            const norm = s.toLowerCase().slice(0, 90);
            if (seenLine.has(norm)) continue;
            seenLine.add(norm);

            const tokens = tokenize(s, true);
            let sScore = hit.score * 0.15;
            for (const t of tokens) {
              if (expanded.has(t)) sScore += expanded.get(t) * 1.8;
            }
            if (/^[•●○]/.test(s)) sScore += 0.6;
            if (/\d+%|\bgrade points?\b|\bcredits?\b/i.test(s)) sScore += 1.2;
            scoredLines.push({ text: s.replace(/^[•●○]\s*/, ""), chunk: c, score: sScore });
          }
        }
      }

      scoredLines.sort((a, b) => b.score - a.score);
      const topItems = scoredLines.slice(0, 5);

      const sectionNames = [...new Set(strongHits.map((h) => h.chunk.section))];
      const intro =
        sectionNames.length === 1
          ? `According to the "${sectionNames[0]}" section of the ${this.data.school} handbook:`
          : `Here is what the ${this.data.school} handbook states across ${sectionNames
              .slice(0, 2)
              .map((s) => `"${s}"`)
              .join(" and ")}:`;

      return {
        paragraphs: [intro],
        bullets: topItems.map((item) => ({
          text: item.text,
          chunk: item.chunk
        })),
        citations: strongHits.map((h) => h.chunk),
        primaryChunk: primary
      };
    }
  }

  /* ---------- DOM & App State ---------- */

  const els = {
    workspace: document.getElementById("workspace"),
    mobileTabs: document.querySelectorAll(".mobile-tab"),
    handbookSummary: document.getElementById("handbook-summary"),
    modelSelect: document.getElementById("model-select"),
    devPanelBtn: document.getElementById("dev-panel-btn"),
    devExitBtn: document.getElementById("dev-exit-btn"),
    devModalExitBtn: document.getElementById("dev-modal-exit-btn"),
    ragStatsText: document.getElementById("rag-stats-text"),
    ragContextBadge: document.getElementById("rag-context-badge"),
    chatMessages: document.getElementById("chat-messages"),
    topicChips: document.getElementById("topic-chips"),
    chatForm: document.getElementById("chat-form"),
    questionInput: document.getElementById("question-input"),
    sendBtn: document.getElementById("send-btn"),
    clearChatBtn: document.getElementById("clear-chat-btn"),

    readerTabs: document.querySelectorAll(".reader-tab"),
    readerSearchRow: document.getElementById("reader-search-row"),
    readerSearchInput: document.getElementById("page-search-input"),
    readerSearchClear: document.getElementById("page-search-clear"),
    readerBody: document.getElementById("reader-body"),

    apiModal: document.getElementById("api-modal"),
    apiModalClose: document.getElementById("api-modal-close"),
    apiProviderSelect: document.getElementById("api-provider-select"),
    apiKeyInput: document.getElementById("api-key-input"),
    apiKeyField: document.getElementById("api-key-field"),
    apiSaveBtn: document.getElementById("api-save-btn"),
    apiClearBtn: document.getElementById("api-clear-btn"),

    uploadPdfBtn: document.getElementById("upload-pdf-btn"),
    uploadModal: document.getElementById("upload-modal"),
    uploadModalClose: document.getElementById("upload-modal-close"),
    pdfDropzone: document.getElementById("pdf-dropzone"),
    pdfFileInput: document.getElementById("pdf-file-input"),
    uploadStatus: document.getElementById("upload-status"),
    exportJsonBtn: document.getElementById("export-json-btn"),
    exportTxtBtn: document.getElementById("export-txt-btn"),
    themeToggleBtn: document.getElementById("theme-toggle-btn"),
    themeLabel: document.getElementById("theme-label"),
    fontSizeBtn: document.getElementById("font-size-btn")
  };

  const STARTER_TOPICS = [
    { cat: "Devices", label: "Cell phone & electronics policy", query: "What is the cell phone and personal electronic devices policy?" },
    { cat: "Dress Code", label: "Hoodies, hats & dress code rules", query: "What are the student dress code rules?" },
    { cat: "Attendance", label: "Absences & tardy consequences", query: "What are the attendance and tardy policies?" },
    { cat: "Academics", label: "Grading scale (K-5 & 6-12)", query: "What is the grading scale and GPA system?" },
    { cat: "Athletics", label: "Eligibility & lettering rules", query: "What are the eligibility and lettering requirements for sports?" },
    { cat: "Weather", label: "Snow days & early closings", query: "How does USD 405 announce snow days and inclement weather closings?" },
    { cat: "Graduation", label: "High school graduation credits", query: "What are the graduation requirements for USD 405?" },
    { cat: "Health", label: "Medications & nurse rules", query: "What is the policy for prescription and OTC medications at school?" }
  ];

  const MODEL_CATALOG = [
    {
      id: "lookup-1.0",
      publicName: "Handbook Lookup 1.0",
      provider: "gemini",
      realModel: "gemini-3.5-flash-lite",
      fallbacks: ["gemini-3.1-flash-lite", "gemini-flash-lite-latest"]
    },
    {
      id: "lookup-1.1",
      publicName: "Handbook Lookup 1.1 Fast",
      provider: "gemini",
      realModel: "gemini-3.1-flash-lite",
      fallbacks: ["gemini-3.5-flash-lite", "gemini-flash-lite-latest"]
    },
    {
      id: "lookup-2.0",
      publicName: "Handbook Lookup 2.0",
      provider: "gemini",
      realModel: "gemini-3-flash-preview",
      fallbacks: ["gemini-flash-latest", "gemini-3.5-flash-lite"]
    },
    {
      id: "lookup-max",
      publicName: "Handbook Lookup Max",
      provider: "gemini",
      realModel: "gemini-flash-latest",
      fallbacks: ["gemini-3-flash-preview", "gemini-3.5-flash-lite"]
    },
    {
      id: "lookup-lite",
      publicName: "Handbook Lookup Lite",
      provider: "gemini",
      realModel: "gemini-flash-lite-latest",
      fallbacks: ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]
    },
    {
      id: "lookup-instant",
      publicName: "Handbook Lookup Instant",
      provider: "builtin",
      realModel: "local-bm25-extractive",
      fallbacks: []
    },
    {
      id: "openai-mini",
      publicName: "Handbook Lookup Custom",
      provider: "openai",
      realModel: "gpt-4o-mini",
      fallbacks: [],
      devOnly: true
    }
  ];

  const SETTINGS_KEY = "lyons_handbook_settings_v3";
  const THEME_KEY = "lyons_handbook_theme_v1";
  const DEV_MODE_KEY = "lyons_handbook_dev_mode_v1";
  const FONT_SCALES = ["sm", "md", "lg"];
  const FONT_LABELS = { sm: "Text: Sm", md: "Text: Md", lg: "Text: Lg" };

  const DEFAULT_KEY_PARTS = [
    "AQ.",
    "Ab8RN6",
    "KiMUYSH1gS44t-",
    "3BxTdCra-1mpptO6",
    "dyX_Nedke4dpjA"
  ];
  const DEFAULT_GEMINI_KEY = DEFAULT_KEY_PARTS.join("");

  const state = {
    rag: null,
    activeReaderTab: "page",
    currentPdfPage: 8,
    highlightTerms: [],
    readerQuery: "",
    theme: "dark",
    fontScale: "md",
    flashPage: false,
    devMode: false,
    settings: {
      modelId: "lookup-1.0",
      apiKey: DEFAULT_GEMINI_KEY
    }
  };

  function getActiveModel() {
    return MODEL_CATALOG.find((m) => m.id === state.settings.modelId) || MODEL_CATALOG[0];
  }

  function isBigBackRuleTrigger(query) {
    const normalized = (query || "").toLowerCase().replace(/[^a-z0-9]/g, "");
    return normalized.includes("bigbackrule");
  }

  function applyTheme(theme) {
    state.theme = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", state.theme);
    if (els.themeLabel) {
      els.themeLabel.textContent = state.theme === "dark" ? "Light" : "Dark";
    }
    try {
      localStorage.setItem(THEME_KEY, state.theme);
    } catch (_) {}
  }

  function setDevMode(enabled, announce = false) {
    state.devMode = Boolean(enabled);
    try {
      sessionStorage.setItem(DEV_MODE_KEY, state.devMode ? "1" : "0");
    } catch (_) {}

    // If exiting dev mode while on a devOnly model, revert to lookup-1.0
    const cur = getActiveModel();
    if (!state.devMode && cur.devOnly) {
      state.settings.modelId = "lookup-1.0";
      state.settings.apiKey = DEFAULT_GEMINI_KEY;
      saveSettings();
    }

    syncSettingsUI();
    updateHandbookHeader();
    refreshExistingCardsForDevMode();

    if (announce) {
      appendDevModeNotice(state.devMode);
    }
  }

  function refreshExistingCardsForDevMode() {
    els.chatMessages.querySelectorAll(".dev-real-tag, .dev-diag").forEach((el) => {
      el.classList.toggle("hidden", !state.devMode);
    });
  }

  function appendDevModeNotice(enabled) {
    const wrap = document.createElement("div");
    wrap.className = "msg msg-assistant";
    const active = getActiveModel();
    if (enabled) {
      wrap.innerHTML = `
        <div class="msg-card">
          <div class="msg-meta">
            <span class="msg-badge">DEV MODE UNLOCKED</span>
            <span class="dev-real-tag">passphrase: BIGBACKRULE</span>
          </div>
          <div class="msg-answer">
            <p><strong>Developer visibility is now ON.</strong> Real underlying model names are revealed in the selector and on every answer card, along with retrieval scores, latency, PDF tools, and API key overrides.</p>
            <p>Active model: <code>${escapeHtml(active.publicName)}</code> → <code>${escapeHtml(active.realModel)}</code></p>
          </div>
          <div class="dev-card-actions">
            <button type="button" class="btn btn-sm btn-primary" data-open-dev-modal>Open Dev Console</button>
            <button type="button" class="btn btn-sm" data-open-pdf-modal>Open PDF Tool</button>
            <button type="button" class="btn btn-sm" data-exit-dev>Exit Dev Mode</button>
          </div>
        </div>
      `;
      wrap.querySelector("[data-open-dev-modal]")?.addEventListener("click", () => {
        els.apiModal?.classList.add("open");
      });
      wrap.querySelector("[data-open-pdf-modal]")?.addEventListener("click", () => {
        els.uploadModal?.classList.add("open");
      });
      wrap.querySelector("[data-exit-dev]")?.addEventListener("click", () => {
        setDevMode(false, true);
      });
    } else {
      wrap.innerHTML = `
        <div class="msg-card">
          <div class="msg-meta">
            <span class="msg-badge">Handbook Lookup</span>
          </div>
          <div class="msg-answer">
            <p>Developer mode has been turned off. Real model names and developer controls are now hidden.</p>
          </div>
        </div>
      `;
    }
    els.chatMessages.appendChild(wrap);
    els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
  }

  function loadSettings() {
    try {
      const savedTheme = localStorage.getItem(THEME_KEY);
      applyTheme(savedTheme === "light" ? "light" : "dark");

      state.devMode = sessionStorage.getItem(DEV_MODE_KEY) === "1";

      const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
      if (saved.modelId && MODEL_CATALOG.some((m) => m.id === saved.modelId)) {
        state.settings.modelId = saved.modelId;
      }
      const model = getActiveModel();
      if (typeof saved.apiKey === "string" && saved.apiKey.trim()) {
        state.settings.apiKey = saved.apiKey.trim();
      } else if (model.provider === "gemini") {
        state.settings.apiKey = DEFAULT_GEMINI_KEY;
      } else {
        state.settings.apiKey = "";
      }
    } catch (_) {
      applyTheme("dark");
    }
    syncSettingsUI();
  }

  function saveSettings() {
    try {
      const toSave = {
        modelId: state.settings.modelId,
        apiKey: state.settings.apiKey === DEFAULT_GEMINI_KEY ? "" : state.settings.apiKey
      };
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(toSave));
    } catch (_) {}
    syncSettingsUI();
    updateHandbookHeader();
  }

  function populateModelSelects() {
    const visibleModels = MODEL_CATALOG.filter((m) => state.devMode || !m.devOnly);

    if (els.modelSelect) {
      els.modelSelect.innerHTML = "";
      for (const m of visibleModels) {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = state.devMode
          ? `${m.publicName} [${m.realModel}]`
          : m.publicName;
        els.modelSelect.appendChild(opt);
      }
      els.modelSelect.value = state.settings.modelId;
    }

    if (els.apiProviderSelect) {
      els.apiProviderSelect.innerHTML = "";
      for (const m of MODEL_CATALOG) {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = `${m.publicName} → ${m.realModel} (${m.provider})`;
        els.apiProviderSelect.appendChild(opt);
      }
      els.apiProviderSelect.value = state.settings.modelId;
    }
  }

  function syncSettingsUI() {
    populateModelSelects();
    const active = getActiveModel();

    els.devPanelBtn?.classList.toggle("hidden", !state.devMode);
    els.uploadPdfBtn?.classList.toggle("hidden", !state.devMode);
    els.devExitBtn?.classList.toggle("hidden", !state.devMode);

    if (els.apiKeyInput && els.apiKeyField) {
      els.apiKeyInput.value =
        state.settings.apiKey === DEFAULT_GEMINI_KEY ? "" : state.settings.apiKey;
      els.apiKeyInput.placeholder =
        active.provider === "gemini"
          ? "Built-in Gemini key active (or paste custom key…)"
          : "Paste your OpenAI API key…";
      els.apiKeyField.classList.toggle("hidden", active.provider === "builtin");
    }
  }

  function initTopics() {
    els.topicChips.innerHTML = "";
    for (const t of STARTER_TOPICS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "topic-chip";
      btn.innerHTML = `
        <span class="topic-chip-cat">${escapeHtml(t.cat)}</span>
        <span class="topic-chip-label">${escapeHtml(t.label)}</span>
      `;
      btn.addEventListener("click", () => submitQuestion(t.query));
      els.topicChips.appendChild(btn);
    }
  }

  function updateHandbookHeader() {
    if (!state.rag) return;
    const d = state.rag.data;
    const active = getActiveModel();
    const sectionCount = (d.sections || []).length;

    if (state.devMode) {
      const jsonKB = Math.round(JSON.stringify(d).length / 1024);
      els.handbookSummary.textContent =
        `${d.school} (${d.schoolYear}) • ${d.totalPages} pages • ${d.totalChunks} RAG chunks (~${jsonKB} KB)`;
      els.ragStatsText.innerHTML =
        `<strong>DEV:</strong> ${d.totalPages} pages / ${d.totalChunks} chunks / ${sectionCount} sections`;
      els.ragContextBadge.textContent = `Real model: ${active.realModel}`;
    } else {
      els.handbookSummary.textContent =
        `${d.school} (${d.schoolYear}) • Parent & Student Policy Guide`;
      els.ragStatsText.innerHTML =
        `<strong>${d.totalPages} pages</strong> • <strong>${sectionCount} policy sections</strong>`;
      els.ragContextBadge.textContent = active.publicName;
    }
  }

  function highlightTextHtml(text, terms) {
    let html = escapeHtml(text);
    if (!terms || !terms.length) return html;
    const valid = [...new Set(terms.filter((t) => t && t.length >= 3))].slice(0, 8);
    if (!valid.length) return html;
    const escaped = valid.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    const re = new RegExp(`\\b(${escaped.join("|")})`, "gi");
    return html.replace(re, "<mark>$1</mark>");
  }

  function renderMarkdownishWithCitations(rawText) {
    const lines = rawText.split(/\n+/);
    const out = [];
    let inList = false;

    const linkifyCitations = (escaped) => {
      return escaped.replace(
        /\[(Handbook p\. \d+|PDF p\. \d+|p\. \d+)\]/gi,
        (match, inner) => {
          const numMatch = inner.match(/\d+/);
          const num = numMatch ? parseInt(numMatch[0], 10) : null;
          let targetPdfPage = null;
          if (num != null) {
            if (/pdf/i.test(inner)) {
              targetPdfPage = num;
            } else {
              const found = state.rag.pages.find((p) => p.printedPage === num);
              targetPdfPage = found ? found.pdfPage : num;
            }
          }
          if (!targetPdfPage) return match;
          return `<button type="button" class="cite-pill" data-pdf-page="${targetPdfPage}">${escapeHtml(inner)}</button>`;
        }
      );
    };

    const formatInline = (text) => {
      let s = escapeHtml(text);
      s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
      s = linkifyCitations(s);
      return s;
    };

    for (const line of lines) {
      const t = line.trim();
      if (!t) continue;
      if (/^[-*•]\s+/.test(t)) {
        if (!inList) {
          out.push("<ul>");
          inList = true;
        }
        out.push(`<li>${formatInline(t.replace(/^[-*•]\s+/, ""))}</li>`);
      } else {
        if (inList) {
          out.push("</ul>");
          inList = false;
        }
        out.push(`<p>${formatInline(t)}</p>`);
      }
    }
    if (inList) out.push("</ul>");
    return out.join("");
  }

  function appendUserMessage(text) {
    const wrap = document.createElement("div");
    wrap.className = "msg msg-user";
    wrap.innerHTML = `<div class="msg-bubble">${escapeHtml(text)}</div>`;
    els.chatMessages.appendChild(wrap);
    els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
  }

  function createAssistantPlaceholder() {
    const active = getActiveModel();
    const wrap = document.createElement("div");
    wrap.className = "msg msg-assistant";
    wrap.innerHTML = `
      <div class="msg-card">
        <div class="msg-meta">
          <span class="msg-badge">${escapeHtml(active.publicName)}</span>
          <span class="dev-real-tag${state.devMode ? "" : " hidden"}">${escapeHtml(active.realModel)}</span>
        </div>
        <div class="loading-bars" aria-label="Looking up handbook policy">
          <div class="shimmer-line" style="width: 92%"></div>
          <div class="shimmer-line" style="width: 78%"></div>
          <div class="shimmer-line" style="width: 58%"></div>
        </div>
      </div>
    `;
    els.chatMessages.appendChild(wrap);
    els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
    return wrap;
  }

  function buildSourcesHtml(hits, queryTerms) {
    if (!hits.length) return "";
    const items = hits
      .map((h, i) => {
        const c = h.chunk;
        const pageStr = formatPageLabel(c);
        const excerptHtml = highlightTextHtml(c.text, queryTerms);
        return `
          <div class="source-item">
            <button type="button" class="source-item-header" data-toggle-source="${i}">
              <span class="source-item-title">
                <span>${escapeHtml(c.section)}</span>
                <span class="source-page-tag">${escapeHtml(pageStr)}</span>
              </span>
              <span>▾</span>
            </button>
            <div class="source-excerpt hidden">
              ${excerptHtml}
              <div class="source-actions">
                <button type="button" class="btn btn-sm" data-pdf-page="${c.pdfPage}">
                  Open full page in Reader →
                </button>
              </div>
            </div>
          </div>
        `;
      })
      .join("");

    return `
      <div class="sources-wrap">
        <p class="sources-heading">Handbook Sources (${hits.length} matching sections)</p>
        <div class="source-list">${items}</div>
      </div>
    `;
  }

  function buildDevDiagHtml(realModel, hits, elapsedMs) {
    const totalWords = hits.reduce((sum, h) => sum + h.chunk.text.split(/\s+/).length, 0);
    const chunkSummary = hits
      .slice(0, 4)
      .map((h) => `${h.chunk.id}:${h.score.toFixed(1)}`)
      .join(", ");
    return `
      <div class="dev-diag${state.devMode ? "" : " hidden"}">
        <span>model=${escapeHtml(realModel)}</span>
        <span>latency=${elapsedMs}ms</span>
        <span>context=${hits.length} chunks (~${totalWords} words)</span>
        <span>top=[${escapeHtml(chunkSummary)}]</span>
      </div>
    `;
  }

  function renderBuiltinCard(cardEl, query, hits, queryTerms, elapsedMs = 0) {
    const answer = state.rag.buildGroundedAnswer(query, hits);
    const active = getActiveModel();
    const publicLabel = active.provider === "builtin" ? active.publicName : "Handbook Lookup Instant";
    const realModel = "local-bm25-extractive";

    els.ragContextBadge.textContent = state.devMode
      ? `Real model: ${realModel} (${elapsedMs}ms)`
      : publicLabel;

    const paragraphsHtml = answer.paragraphs
      .map((p) => `<p>${escapeHtml(p)}</p>`)
      .join("");

    const bulletsHtml = answer.bullets.length
      ? `<ul>${answer.bullets
          .map(
            (b) =>
              `<li>${highlightTextHtml(b.text, queryTerms)} <button type="button" class="cite-pill" data-pdf-page="${b.chunk.pdfPage}">${escapeHtml(formatShortCite(b.chunk))}</button></li>`
          )
          .join("")}</ul>`
      : "";

    cardEl.innerHTML = `
      <div class="msg-card">
        <div class="msg-meta">
          <div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap;">
            <span class="msg-badge">${escapeHtml(publicLabel)}</span>
            <span class="dev-real-tag${state.devMode ? "" : " hidden"}">${escapeHtml(realModel)}</span>
          </div>
          <div class="msg-meta-right">
            <span>${hits.length} sections</span>
            <button type="button" class="copy-btn" data-copy-answer>Copy</button>
          </div>
        </div>
        <div class="msg-answer">
          ${paragraphsHtml}
          ${bulletsHtml}
        </div>
        ${buildDevDiagHtml(realModel, hits, elapsedMs)}
        ${buildSourcesHtml(hits, queryTerms)}
      </div>
    `;
    wireCardEvents(cardEl, queryTerms);
  }

  function renderAICard(cardEl, publicLabel, realModel, aiText, hits, queryTerms, elapsedMs) {
    els.ragContextBadge.textContent = state.devMode
      ? `Real model: ${realModel} (${elapsedMs}ms)`
      : publicLabel;

    cardEl.innerHTML = `
      <div class="msg-card">
        <div class="msg-meta">
          <div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap;">
            <span class="msg-badge">${escapeHtml(publicLabel)}</span>
            <span class="dev-real-tag${state.devMode ? "" : " hidden"}">${escapeHtml(realModel)}</span>
          </div>
          <div class="msg-meta-right">
            <span>${hits.length} sections</span>
            <button type="button" class="copy-btn" data-copy-answer>Copy</button>
          </div>
        </div>
        <div class="msg-answer">
          ${renderMarkdownishWithCitations(aiText, hits)}
        </div>
        ${buildDevDiagHtml(realModel, hits, elapsedMs)}
        ${buildSourcesHtml(hits, queryTerms)}
      </div>
    `;
    wireCardEvents(cardEl, queryTerms);
  }

  function wireCardEvents(cardEl, queryTerms) {
    const copyBtn = cardEl.querySelector("[data-copy-answer]");
    if (copyBtn) {
      copyBtn.addEventListener("click", async () => {
        const text = cardEl.querySelector(".msg-answer")?.innerText?.trim() || "";
        if (!text) return;
        try {
          await navigator.clipboard.writeText(text);
          copyBtn.textContent = "Copied";
          setTimeout(() => {
            copyBtn.textContent = "Copy";
          }, 1400);
        } catch (_) {}
      });
    }

    cardEl.querySelectorAll("[data-toggle-source]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const body = btn.nextElementSibling;
        if (body) body.classList.toggle("hidden");
      });
    });

    cardEl.querySelectorAll("[data-pdf-page]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pdfPage = parseInt(btn.getAttribute("data-pdf-page"), 10);
        if (!Number.isNaN(pdfPage)) {
          state.flashPage = true;
          openPageInReader(pdfPage, queryTerms);
        }
      });
    });
  }

  async function callExternalAI(query, hits) {
    const active = getActiveModel();
    const contextText = hits
      .map((h) => {
        const c = h.chunk;
        const cite = c.printedPage != null ? `Handbook p. ${c.printedPage}` : `PDF p. ${c.pdfPage}`;
        return `[${cite} | Section: ${c.section}]\n${c.text}`;
      })
      .join("\n\n---\n\n");

    const systemPrompt =
      `You are a helpful school handbook assistant for ${state.rag.data.school}. ` +
      `Answer the user's question ONLY using the retrieved handbook excerpts below. ` +
      `Be concise, accurate, and cite page references in brackets like [Handbook p. 29] or [PDF p. 36]. ` +
      `If the excerpts do not contain the answer, clearly say so.`;

    const userPrompt = `HANDBOOK EXCERPTS:\n${contextText}\n\nUSER QUESTION: ${query}`;

    if (active.provider === "gemini") {
      const apiKey = state.settings.apiKey || DEFAULT_GEMINI_KEY;
      const modelsToTry = [active.realModel, ...(active.fallbacks || [])];
      let lastErr = null;
      for (const model of modelsToTry) {
        const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${encodeURIComponent(
          apiKey
        )}`;
        const res = await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            systemInstruction: { parts: [{ text: systemPrompt }] },
            contents: [{ role: "user", parts: [{ text: userPrompt }] }],
            generationConfig: { temperature: 0.2 }
          })
        });
        if (!res.ok) {
          const err = await res.text();
          lastErr = new Error(`API error (${res.status}): ${err.slice(0, 160)}`);
          continue;
        }
        const json = await res.json();
        const parts = json?.candidates?.[0]?.content?.parts || [];
        const reply = parts
          .filter((p) => !p.thought && typeof p.text === "string")
          .map((p) => p.text)
          .join("\n")
          .trim();
        if (!reply) {
          lastErr = new Error("Empty model response.");
          continue;
        }
        return {
          publicLabel: active.publicName,
          realModel: model,
          text: reply
        };
      }
      throw lastErr || new Error("Lookup request failed.");
    }

    if (active.provider === "openai") {
      const res = await fetch("https://api.openai.com/v1/chat/completions", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${state.settings.apiKey}`
        },
        body: JSON.stringify({
          model: active.realModel,
          temperature: 0.2,
          messages: [
            { role: "system", content: systemPrompt },
            { role: "user", content: userPrompt }
          ]
        })
      });
      if (!res.ok) {
        const err = await res.text();
        throw new Error(`OpenAI API error (${res.status}): ${err.slice(0, 160)}`);
      }
      const json = await res.json();
      const reply = json?.choices?.[0]?.message?.content;
      if (!reply) throw new Error("OpenAI returned an empty response.");
      return {
        publicLabel: active.publicName,
        realModel: active.realModel,
        text: reply
      };
    }

    throw new Error("Unsupported engine");
  }

  async function submitQuestion(rawQuestion) {
    const query = (rawQuestion || "").trim();
    if (!query || !state.rag) return;

    els.questionInput.value = "";
    els.questionInput.style.height = "auto";
    appendUserMessage(query);

    // Secret Dev Mode passphrase check
    if (isBigBackRuleTrigger(query)) {
      setDevMode(!state.devMode, true);
      return;
    }

    const startTime = Date.now();
    const placeholder = createAssistantPlaceholder();
    const hits = state.rag.search(query, 5);
    const { queryWords } = state.rag.expandQuery(query);

    if (hits.length) {
      state.currentPdfPage = hits[0].chunk.pdfPage;
      state.highlightTerms = queryWords;
      if (state.activeReaderTab === "page") {
        renderReader();
      }
    }

    const active = getActiveModel();
    const apiKey = active.provider === "gemini"
      ? (state.settings.apiKey || DEFAULT_GEMINI_KEY)
      : state.settings.apiKey;
    const useExternal = active.provider !== "builtin" && Boolean((apiKey || "").trim()) && hits.length > 0;

    if (!useExternal) {
      renderBuiltinCard(placeholder, query, hits, queryWords, Date.now() - startTime);
      els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
      return;
    }

    try {
      const reply = await callExternalAI(query, hits);
      renderAICard(
        placeholder,
        reply.publicLabel,
        reply.realModel,
        reply.text,
        hits,
        queryWords,
        Date.now() - startTime
      );
    } catch (err) {
      renderBuiltinCard(placeholder, query, hits, queryWords, Date.now() - startTime);
      if (state.devMode) {
        const notice = document.createElement("div");
        notice.className = "form-help";
        notice.style.color = "var(--warning)";
        notice.style.marginTop = "0.5rem";
        notice.textContent = `Dev fallback note: ${err.message}`;
        placeholder.querySelector(".msg-card")?.appendChild(notice);
      }
    }
    els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
  }

  function openPageInReader(pdfPage, highlightTerms = []) {
    const total = state.rag.pages.length;
    state.currentPdfPage = Math.max(1, Math.min(total, pdfPage));
    state.highlightTerms = highlightTerms;
    state.activeReaderTab = "page";
    syncReaderTabsUI();
    renderReader();
    if (window.innerWidth <= 960) {
      setMobileView("reader");
    }
  }

  function syncReaderTabsUI() {
    els.readerTabs.forEach((t) => {
      t.classList.toggle("active", t.dataset.tab === state.activeReaderTab);
    });
    const showSearch = state.activeReaderTab === "toc" || state.activeReaderTab === "search";
    els.readerSearchRow.classList.toggle("hidden", !showSearch);
    if (state.activeReaderTab === "toc") {
      els.readerSearchInput.placeholder = "Filter sections (e.g. dress code, eligibility, bus)...";
    } else if (state.activeReaderTab === "search") {
      els.readerSearchInput.placeholder = "Search full handbook text across all pages...";
    }
  }

  function renderReader() {
    if (!state.rag) return;
    if (state.activeReaderTab === "page") {
      renderPageReader();
    } else if (state.activeReaderTab === "toc") {
      renderTocView();
    } else {
      renderSearchView();
    }
  }

  function renderPageReader() {
    const total = state.rag.pages.length;
    const pageObj = state.rag.pageMap.get(state.currentPdfPage) || state.rag.pages[0];
    const printedLabel =
      pageObj.printedPage != null ? `Handbook p. ${pageObj.printedPage}` : "Front Matter";

    const flashClass = state.flashPage ? " flash" : "";
    state.flashPage = false;

    els.readerBody.innerHTML = `
      <div class="page-nav">
        <button type="button" class="btn btn-sm" id="prev-page-btn" ${pageObj.pdfPage <= 1 ? "disabled" : ""}>← Prev</button>
        <div class="page-counter">
          <span>PDF p.</span>
          <input id="page-jump-input" class="page-jump-input" type="number" min="1" max="${total}" value="${pageObj.pdfPage}" aria-label="PDF page number" />
          <span>/ ${total} • ${escapeHtml(printedLabel)}</span>
        </div>
        <button type="button" class="btn btn-sm" id="next-page-btn" ${pageObj.pdfPage >= total ? "disabled" : ""}>Next →</button>
      </div>
      <div class="page-paper${flashClass}" data-font-scale="${state.fontScale}">${highlightTextHtml(pageObj.text || "(Blank or cover page)", state.highlightTerms)}</div>
    `;
    if (flashClass) {
      setTimeout(() => {
        els.readerBody.querySelector(".page-paper")?.classList.remove("flash");
      }, 900);
    }

    document.getElementById("prev-page-btn")?.addEventListener("click", () => {
      openPageInReader(state.currentPdfPage - 1, state.highlightTerms);
    });
    document.getElementById("next-page-btn")?.addEventListener("click", () => {
      openPageInReader(state.currentPdfPage + 1, state.highlightTerms);
    });
    const jumpInput = document.getElementById("page-jump-input");
    jumpInput?.addEventListener("change", () => {
      const n = parseInt(jumpInput.value, 10);
      if (!Number.isNaN(n)) openPageInReader(n, state.highlightTerms);
    });
  }

  function renderTocView() {
    const filter = (state.readerQuery || "").trim().toLowerCase();
    const sections = state.rag.sections.filter((s) =>
      !filter || s.title.toLowerCase().includes(filter) || s.group.toLowerCase().includes(filter)
    );

    if (!sections.length) {
      els.readerBody.innerHTML = `<p class="form-help">No sections match "${escapeHtml(filter)}".</p>`;
      return;
    }

    const groups = new Map();
    for (const s of sections) {
      if (!groups.has(s.group)) groups.set(s.group, []);
      groups.get(s.group).push(s);
    }

    let html = "";
    for (const [groupName, items] of groups.entries()) {
      html += `<div class="toc-group-title">${escapeHtml(groupName)} (${items.length})</div>`;
      html += `<div class="toc-list">`;
      for (const item of items) {
        const pg = item.printedPage != null ? `p. ${item.printedPage} (PDF ${item.pdfPage})` : `PDF ${item.pdfPage}`;
        html += `
          <button type="button" class="toc-item" data-pdf-page="${item.pdfPage}">
            <span>${escapeHtml(item.title)}</span>
            <span class="toc-item-page">${escapeHtml(pg)}</span>
          </button>
        `;
      }
      html += `</div>`;
    }

    els.readerBody.innerHTML = html;
    els.readerBody.querySelectorAll("[data-pdf-page]").forEach((btn) => {
      btn.addEventListener("click", () => {
        openPageInReader(parseInt(btn.dataset.pdfPage, 10));
      });
    });
  }

  function renderSearchView() {
    const q = (state.readerQuery || "").trim();
    if (!q) {
      els.readerBody.innerHTML = `
        <div class="info-callout">
          Type any keyword above (such as <strong>cell phone</strong>, <strong>inseam</strong>, <strong>tardy</strong>, or <strong>suspension</strong>) to search across all ${state.rag.data.totalPages} pages.
        </div>
      `;
      return;
    }

    const hits = state.rag.search(q, 15);
    const { queryWords } = state.rag.expandQuery(q);
    if (!hits.length) {
      els.readerBody.innerHTML = `<p class="form-help">No matching passages found for "${escapeHtml(q)}".</p>`;
      return;
    }

    els.readerBody.innerHTML = `
      <div class="search-hits">
        ${hits
          .map((h) => {
            const c = h.chunk;
            const snippet = c.text.length > 260 ? c.text.slice(0, 260) + "…" : c.text;
            return `
              <button type="button" class="search-hit" data-pdf-page="${c.pdfPage}">
                <div class="search-hit-top">
                  <span>${escapeHtml(c.section)}</span>
                  <span>${escapeHtml(formatPageLabel(c))}</span>
                </div>
                <div class="search-hit-snippet">${highlightTextHtml(snippet, queryWords)}</div>
              </button>
            `;
          })
          .join("")}
      </div>
    `;

    els.readerBody.querySelectorAll("[data-pdf-page]").forEach((btn) => {
      btn.addEventListener("click", () => {
        openPageInReader(parseInt(btn.dataset.pdfPage, 10), queryWords);
      });
    });
  }

  function setMobileView(view) {
    els.workspace.setAttribute("data-mobile-view", view);
    els.mobileTabs.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.mobileView === view);
    });
  }

  async function ensurePdfJsLoaded() {
    if (window.pdfjsLib) return window.pdfjsLib;
    await new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.min.js";
      s.onload = resolve;
      s.onerror = () => reject(new Error("Could not load PDF.js library from CDN."));
      document.head.appendChild(s);
    });
    window.pdfjsLib.GlobalWorkerOptions.workerSrc =
      "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";
    return window.pdfjsLib;
  }

  function chunkPlainPages(pages, fileName) {
    const chunks = [];
    const sections = [];
    let cid = 0;

    for (const p of pages) {
      const text = (p.text || "").trim();
      if (!text) continue;
      const lines = text.split(/\n+/).map((l) => l.trim()).filter(Boolean);
      const heading = lines.find((l) => l.length > 3 && l.length < 75) || `Page ${p.pdfPage}`;
      sections.push({
        title: heading,
        group: "Uploaded Document",
        pdfPage: p.pdfPage,
        printedPage: null
      });

      let buf = "";
      for (const para of lines) {
        if (buf && buf.length + para.length > 1350) {
          cid += 1;
          chunks.push({
            id: `u${cid}`,
            pdfPage: p.pdfPage,
            printedPage: null,
            group: "Uploaded Document",
            section: heading,
            text: buf.trim()
          });
          buf = para;
        } else {
          buf += (buf ? "\n\n" : "") + para;
        }
      }
      if (buf.trim()) {
        cid += 1;
        chunks.push({
          id: `u${cid}`,
          pdfPage: p.pdfPage,
          printedPage: null,
          group: "Uploaded Document",
          section: heading,
          text: buf.trim()
        });
      }
    }

    return {
      school: fileName.replace(/\.(pdf|txt|json)$/i, ""),
      title: fileName,
      schoolYear: "Custom Upload",
      sourceUrl: "",
      totalPages: pages.length,
      totalChunks: chunks.length,
      sections,
      pages,
      chunks
    };
  }

  async function handleCustomFile(file) {
    if (!file) return;
    els.uploadStatus.classList.remove("hidden");
    els.uploadStatus.textContent = `Reading "${file.name}" (${(file.size / 1024 / 1024).toFixed(2)} MB)...`;

    try {
      let newData = null;
      if (file.name.toLowerCase().endsWith(".json")) {
        newData = JSON.parse(await file.text());
      } else if (file.name.toLowerCase().endsWith(".txt")) {
        const raw = await file.text();
        const blocks = raw.split(/\n{3,}/);
        const pages = blocks.map((b, i) => ({ pdfPage: i + 1, printedPage: null, text: b.trim() }));
        newData = chunkPlainPages(pages, file.name);
      } else if (file.name.toLowerCase().endsWith(".pdf")) {
        const pdfjsLib = await ensurePdfJsLoaded();
        const buf = await file.arrayBuffer();
        const pdf = await pdfjsLib.getDocument({ data: buf }).promise;
        const pages = [];
        for (let i = 1; i <= pdf.numPages; i++) {
          els.uploadStatus.textContent = `Extracting page ${i} of ${pdf.numPages}...`;
          const page = await pdf.getPage(i);
          const content = await page.getTextContent();
          const strings = content.items.map((it) => it.str);
          pages.push({ pdfPage: i, printedPage: null, text: strings.join(" ").replace(/\s+/g, " ").trim() });
        }
        newData = chunkPlainPages(pages, file.name);
      } else {
        throw new Error("Please select a .pdf, .json, or .txt file.");
      }

      state.rag.loadData(newData);
      updateHandbookHeader();
      openPageInReader(1);
      const compactKB = Math.round(JSON.stringify(newData).length / 1024);
      els.uploadStatus.textContent =
        `Loaded "${file.name}"! Shrunk from ${(file.size / 1024).toFixed(0)} KB to ${compactKB} KB (${newData.totalChunks} chunks). Ready to ask questions or export.`;
    } catch (err) {
      els.uploadStatus.textContent = `Error: ${err.message}`;
    }
  }

  function downloadFile(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function bindEvents() {
    els.chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      submitQuestion(els.questionInput.value);
    });

    els.questionInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        submitQuestion(els.questionInput.value);
      }
    });

    els.questionInput.addEventListener("input", () => {
      els.questionInput.style.height = "auto";
      els.questionInput.style.height = Math.min(140, els.questionInput.scrollHeight) + "px";
    });

    els.clearChatBtn.addEventListener("click", () => {
      const msgs = els.chatMessages.querySelectorAll(".msg");
      msgs.forEach((m) => m.remove());
    });

    els.mobileTabs.forEach((btn) => {
      btn.addEventListener("click", () => setMobileView(btn.dataset.mobileView));
    });

    els.readerTabs.forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeReaderTab = btn.dataset.tab;
        syncReaderTabsUI();
        renderReader();
      });
    });

    els.readerSearchInput.addEventListener("input", () => {
      state.readerQuery = els.readerSearchInput.value;
      renderReader();
    });

    els.readerSearchClear.addEventListener("click", () => {
      state.readerQuery = "";
      els.readerSearchInput.value = "";
      renderReader();
    });

    els.modelSelect?.addEventListener("change", () => {
      const nextId = els.modelSelect.value;
      const model = MODEL_CATALOG.find((m) => m.id === nextId);
      if (!model) return;
      state.settings.modelId = model.id;
      if (model.provider === "gemini" && !state.settings.apiKey) {
        state.settings.apiKey = DEFAULT_GEMINI_KEY;
      }
      saveSettings();
    });

    const openApiModal = () => {
      if (!state.devMode) return;
      syncSettingsUI();
      els.apiModal?.classList.add("open");
    };
    const closeApiModal = () => els.apiModal?.classList.remove("open");
    els.devPanelBtn?.addEventListener("click", openApiModal);
    els.devExitBtn?.addEventListener("click", () => setDevMode(false, true));
    els.devModalExitBtn?.addEventListener("click", () => {
      closeApiModal();
      setDevMode(false, true);
    });
    els.apiModalClose?.addEventListener("click", closeApiModal);
    els.apiModal?.addEventListener("click", (e) => {
      if (e.target === els.apiModal) closeApiModal();
    });
    els.apiProviderSelect?.addEventListener("change", () => {
      const model = MODEL_CATALOG.find((m) => m.id === els.apiProviderSelect.value) || MODEL_CATALOG[0];
      els.apiKeyField?.classList.toggle("hidden", model.provider === "builtin");
      if (els.apiKeyInput) {
        els.apiKeyInput.placeholder =
          model.provider === "gemini"
            ? "Built-in Gemini key active (or paste custom key…)"
            : "Paste your OpenAI API key…";
      }
    });
    els.apiSaveBtn?.addEventListener("click", () => {
      const model = MODEL_CATALOG.find((m) => m.id === els.apiProviderSelect.value) || MODEL_CATALOG[0];
      const entered = (els.apiKeyInput?.value || "").trim();
      state.settings.modelId = model.id;
      state.settings.apiKey =
        model.provider === "gemini" && !entered ? DEFAULT_GEMINI_KEY : entered;
      saveSettings();
      closeApiModal();
    });
    els.apiClearBtn?.addEventListener("click", () => {
      state.settings = { modelId: "lookup-1.0", apiKey: DEFAULT_GEMINI_KEY };
      saveSettings();
      closeApiModal();
    });

    const openUploadModal = () => els.uploadModal.classList.add("open");
    const closeUploadModal = () => els.uploadModal.classList.remove("open");
    els.uploadPdfBtn.addEventListener("click", openUploadModal);
    els.uploadModalClose.addEventListener("click", closeUploadModal);
    els.uploadModal.addEventListener("click", (e) => {
      if (e.target === els.uploadModal) closeUploadModal();
    });

    els.pdfDropzone.addEventListener("click", () => els.pdfFileInput.click());
    els.pdfFileInput.addEventListener("change", () => {
      if (els.pdfFileInput.files?.[0]) handleCustomFile(els.pdfFileInput.files[0]);
    });
    els.pdfDropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      els.pdfDropzone.classList.add("drag-over");
    });
    els.pdfDropzone.addEventListener("dragleave", () => {
      els.pdfDropzone.classList.remove("drag-over");
    });
    els.pdfDropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      els.pdfDropzone.classList.remove("drag-over");
      if (e.dataTransfer?.files?.[0]) handleCustomFile(e.dataTransfer.files[0]);
    });

    els.exportJsonBtn.addEventListener("click", () => {
      if (!state.rag) return;
      downloadFile(
        "handbook-compact.json",
        JSON.stringify(state.rag.data, null, 2),
        "application/json"
      );
    });
    els.exportTxtBtn.addEventListener("click", () => {
      if (!state.rag) return;
      const txt = state.rag.pages
        .map((p) => `=== PDF PAGE ${p.pdfPage}${p.printedPage != null ? ` (Handbook Page ${p.printedPage})` : ""} ===\n${p.text}`)
        .join("\n\n");
      downloadFile("handbook-text.txt", txt, "text/plain");
    });

    els.themeToggleBtn?.addEventListener("click", () => {
      applyTheme(state.theme === "dark" ? "light" : "dark");
    });

    els.fontSizeBtn?.addEventListener("click", () => {
      const idx = (FONT_SCALES.indexOf(state.fontScale) + 1) % FONT_SCALES.length;
      state.fontScale = FONT_SCALES[idx];
      els.fontSizeBtn.textContent = FONT_LABELS[state.fontScale];
      if (state.activeReaderTab === "page") {
        renderPageReader();
      }
    });
  }

  async function boot() {
    loadSettings();
    initTopics();
    bindEvents();

    let data = window.HANDBOOK_DATA;
    if (!data) {
      const res = await fetch("data/handbook.json");
      data = await res.json();
    }
    state.rag = new HandbookRAG(data);
    updateHandbookHeader();
    syncReaderTabsUI();
    openPageInReader(8);
  }

  boot().catch((err) => {
    console.error("Failed to initialize Handbook AI:", err);
    if (els.handbookSummary) {
      els.handbookSummary.textContent = `Error loading handbook index: ${err.message}`;
    }
  });
})();
