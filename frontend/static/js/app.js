let syllabusTree = {};
let tutorMode = "simple";
let activeQuiz = [];
let trendChart = null;
let masteryChart = null;

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

async function fetchSyllabusAndBind(subjId, unitId, topicId) {
  const res = await fetch("/api/syllabus");
  const data = await res.json();
  syllabusTree = data.tree || {};

  const chunkBadge = document.getElementById("chunk-count-badge");
  if (chunkBadge) chunkBadge.textContent = `${data.total_chunks} chunks`;

  renderSyllabusTree(syllabusTree);
  renderDocuments(data.documents || []);

  const subjSel = document.getElementById(subjId);
  const unitSel = document.getElementById(unitId);
  const topicSel = document.getElementById(topicId);
  if (!subjSel || !unitSel || !topicSel) return;

  const populateSubjects = () => {
    const prev = subjSel.value;
    subjSel.innerHTML = `<option value="">All Subjects</option>`;
    Object.keys(syllabusTree).sort().forEach((s) => {
      subjSel.innerHTML += `<option value="${esc(s)}">${esc(s)}</option>`;
    });
    if (prev && syllabusTree[prev]) subjSel.value = prev;
    populateUnits();
  };

  const populateUnits = () => {
    const s = subjSel.value;
    unitSel.innerHTML = `<option value="">All Units</option>`;
    if (s && syllabusTree[s]) {
      Object.keys(syllabusTree[s]).forEach((u) => {
        unitSel.innerHTML += `<option value="${esc(u)}">${esc(u)}</option>`;
      });
    }
    populateTopics();
  };

  const populateTopics = () => {
    const s = subjSel.value;
    const u = unitSel.value;
    topicSel.innerHTML = `<option value="">All Topics</option>`;
    if (s && u && syllabusTree[s]?.[u]) {
      syllabusTree[s][u].forEach((t) => {
        topicSel.innerHTML += `<option value="${esc(t)}">${esc(t)}</option>`;
      });
    }
  };

  subjSel.onchange = populateUnits;
  unitSel.onchange = populateTopics;
  populateSubjects();
}

function renderSyllabusTree(tree) {
  const container = document.getElementById("syllabus-tree");
  if (!container) return;
  const subjects = Object.keys(tree);
  if (!subjects.length) {
    container.innerHTML = `<p style="color:#64748b; font-size:0.86rem;">No study materials indexed yet.</p>`;
    return;
  }
  container.innerHTML = subjects
    .map((subj) => {
      const unitsHtml = Object.entries(tree[subj])
        .map(([unit, topics]) => {
          const topicsHtml = topics
            .map(
              (t) =>
                `<div class="tree-topic" data-subj="${esc(subj)}" data-unit="${esc(unit)}" data-topic="${esc(t)}">• ${esc(t)}</div>`
            )
            .join("");
          return `<div class="tree-unit">📂 ${esc(unit)}</div>${topicsHtml}`;
        })
        .join("");
      return `<div class="tree-subj">📘 ${esc(subj)}</div>${unitsHtml}`;
    })
    .join("");

  container.querySelectorAll(".tree-topic").forEach((el) => {
    el.addEventListener("click", () => {
      const sSel = document.getElementById("ask-subject");
      const uSel = document.getElementById("ask-unit");
      const tSel = document.getElementById("ask-topic");
      if (sSel && uSel && tSel) {
        sSel.value = el.dataset.subj;
        sSel.dispatchEvent(new Event("change"));
        uSel.value = el.dataset.unit;
        uSel.dispatchEvent(new Event("change"));
        tSel.value = el.dataset.topic;
        const askInput = document.getElementById("ask-input");
        if (askInput) askInput.value = `Explain ${el.dataset.topic} in detail.`;
      }
    });
  });
}

function renderDocuments(docs) {
  const el = document.getElementById("doc-list");
  if (!el) return;
  if (!docs.length) {
    el.innerHTML = `<p style="color:#64748b; font-size:0.85rem;">No documents uploaded.</p>`;
    return;
  }
  el.innerHTML = docs
    .map(
      (d) => `
      <div class="doc-item">
        <div>
          <strong>${esc(d.filename)}</strong><br />
          <span style="color:#64748b;">${esc(d.subject)} • ${d.chunk_count} chunks</span>
        </div>
        <button class="btn btn-danger btn-sm" onclick="deleteDoc(${d.id})">Delete</button>
      </div>`
    )
    .join("");
}

async function deleteDoc(docId) {
  if (!confirm("Remove this document and its chunks from the RAG index?")) return;
  await fetch(`/api/documents/${docId}`, { method: "DELETE" });
  fetchSyllabusAndBind("ask-subject", "ask-unit", "ask-topic");
}

/* ---------- Library & RAG Tutor Page ---------- */
async function refreshLLMStatus() {
  const pill = document.getElementById("nav-llm-mode");
  if (!pill) return;
  try {
    const res = await fetch("/api/llm-config");
    const st = await res.json();
    pill.textContent = st.active_mode === "gemini" ? `Gemini (${st.gemini_model})` : st.active_mode;
    const modelSel = document.getElementById("cfg-gemini-model");
    if (modelSel && st.gemini_model) modelSel.value = st.gemini_model;
    const ollInput = document.getElementById("cfg-ollama-model");
    if (ollInput && st.ollama_model) ollInput.value = st.ollama_model;
  } catch (_) {}
}

async function handleUpload(e) {
  e.preventDefault();
  const status = document.getElementById("upload-status");
  const btn = document.getElementById("upload-btn");
  const fileInput = document.getElementById("up-file");
  if (!fileInput.files.length) return;

  const fd = new FormData();
  fd.append("file", fileInput.files[0]);
  fd.append("subject", document.getElementById("up-subject").value);
  fd.append("unit", document.getElementById("up-unit").value);

  btn.disabled = true;
  status.className = "status-banner";
  try {
    const res = await fetch("/api/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Upload failed.");
    status.className = "status-banner success";
    status.textContent = `Indexed "${data.document.filename}" (${data.chunks_added} chunks added).`;
    document.getElementById("upload-form").reset();
    document.getElementById("up-unit").value = "Unit 1: Core Concepts";
    await fetchSyllabusAndBind("ask-subject", "ask-unit", "ask-topic");
  } catch (err) {
    status.className = "status-banner error";
    status.textContent = err.message;
  } finally {
    btn.disabled = false;
  }
}

async function handleAsk(e) {
  e.preventDefault();
  const btn = document.getElementById("ask-btn");
  const question = document.getElementById("ask-input").value.trim();
  if (!question) return;

  btn.disabled = true;
  btn.textContent = "⏳ Thinking...";
  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        subject: document.getElementById("ask-subject").value,
        unit: document.getElementById("ask-unit").value,
        topic: document.getElementById("ask-topic").value,
        mode: tutorMode,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Query failed.");

    document.getElementById("ask-result-wrap").style.display = "block";
    document.getElementById("ask-provider-badge").textContent = data.provider;
    document.getElementById("ask-answer").textContent = data.answer;

    const citEl = document.getElementById("ask-citations");
    citEl.innerHTML = (data.citations || [])
      .map(
        (c) => `
        <div class="citation-card">
          <div class="cit-head">[Source ${c.source_num}] ${esc(c.topic)} (${(c.score * 100).toFixed(0)}%)</div>
          <div style="color:#64748b; margin-bottom:4px;">${esc(c.subject)} › ${esc(c.unit)}</div>
          <div>${esc(c.excerpt)}</div>
        </div>`
      )
      .join("");
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "✨ Ask RAG Tutor";
  }
}

async function handleSummarize() {
  const btn = document.getElementById("summarize-btn");
  btn.disabled = true;
  btn.textContent = "⏳ Summarizing...";
  try {
    const res = await fetch("/api/summarize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        subject: document.getElementById("ask-subject").value,
        unit: document.getElementById("ask-unit").value,
        topic: document.getElementById("ask-topic").value,
      }),
    });
    const data = await res.json();
    document.getElementById("summary-result-wrap").style.display = "block";
    document.getElementById("summary-provider-badge").textContent = data.provider || "offline_rag";
    document.getElementById("summary-text").textContent = data.summary;
    document.getElementById("summary-terms").innerHTML = (data.key_terms || [])
      .map((t) => `<span class="tag">${esc(t)}</span>`)
      .join("");
  } finally {
    btn.disabled = false;
    btn.textContent = "📝 Summarize Selected Scope";
  }
}

/* ---------- Practice Page (Quiz + Flashcards) ---------- */
async function handleGenerateQuiz() {
  const btn = document.getElementById("gen-quiz-btn");
  btn.disabled = true;
  btn.textContent = "⏳ Building Quiz...";
  try {
    const res = await fetch("/api/quiz/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        subject: document.getElementById("prac-subject").value,
        unit: document.getElementById("prac-unit").value,
        topic: document.getElementById("prac-topic").value,
        num_questions: parseInt(document.getElementById("prac-count").value || "5", 10),
      }),
    });
    const data = await res.json();
    activeQuiz = data.questions || [];
    if (!activeQuiz.length) {
      alert(data.error || "No questions could be generated for this filter.");
      return;
    }
    document.getElementById("quiz-section").style.display = "block";
    document.getElementById("quiz-provider-badge").textContent = data.provider;
    document.getElementById("quiz-score-banner").className = "status-banner";
    document.getElementById("submit-quiz-btn").disabled = false;

    const container = document.getElementById("quiz-container");
    container.innerHTML = activeQuiz
      .map(
        (q, qi) => `
        <div class="quiz-q" id="quiz-q-${qi}">
          <div class="quiz-q-title">Q${qi + 1}. ${esc(q.question)} <span class="tag" style="margin-left:6px;">${esc(q.topic)}</span></div>
          ${q.options
            .map(
              (opt, oi) => `
              <label class="quiz-opt" id="opt-${qi}-${oi}">
                <input type="radio" name="q_${qi}" value="${oi}" />
                <span><strong>${String.fromCharCode(65 + oi)}.</strong> ${esc(opt)}</span>
              </label>`
            )
            .join("")}
          <div class="quiz-exp" id="exp-${qi}" style="display:none;"></div>
        </div>`
      )
      .join("");
  } finally {
    btn.disabled = false;
    btn.textContent = "🎯 Generate Topic Quiz";
  }
}

async function handleSubmitQuiz() {
  if (!activeQuiz.length) return;
  const answers = activeQuiz.map((q, qi) => {
    const checked = document.querySelector(`input[name="q_${qi}"]:checked`);
    return {
      ...q,
      selected_index: checked ? parseInt(checked.value, 10) : null,
    };
  });

  const res = await fetch("/api/quiz/submit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      subject: document.getElementById("prac-subject").value || activeQuiz[0].subject,
      unit: document.getElementById("prac-unit").value || "All Units",
      topic: document.getElementById("prac-topic").value || "All Topics",
      answers,
    }),
  });
  const result = await res.json();

  result.review.forEach((rev, qi) => {
    const correctEl = document.getElementById(`opt-${qi}-${rev.correct_index}`);
    if (correctEl) correctEl.classList.add("correct");
    if (rev.selected_index !== null && !rev.is_correct) {
      const wrongEl = document.getElementById(`opt-${qi}-${rev.selected_index}`);
      if (wrongEl) wrongEl.classList.add("wrong");
    }
    const expEl = document.getElementById(`exp-${qi}`);
    if (expEl) {
      expEl.style.display = "block";
      expEl.textContent = (rev.is_correct ? "✅ Correct! " : "❌ Incorrect. ") + rev.explanation;
    }
  });

  const banner = document.getElementById("quiz-score-banner");
  banner.className = `status-banner ${result.percentage >= 70 ? "success" : "error"}`;
  const weakNote = result.weak_topics.length
    ? ` | Weak topics flagged for revision: ${result.weak_topics.join(", ")}`
    : " | Great mastery across all tested topics!";
  banner.textContent = `Score: ${result.score}/${result.total_questions} (${result.percentage}%)${weakNote}`;
  document.getElementById("submit-quiz-btn").disabled = true;
}

async function handleGenerateFlashcards() {
  const btn = document.getElementById("gen-cards-btn");
  btn.disabled = true;
  btn.textContent = "⏳ Generating Cards...";
  try {
    const res = await fetch("/api/flashcards/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        subject: document.getElementById("prac-subject").value,
        unit: document.getElementById("prac-unit").value,
        topic: document.getElementById("prac-topic").value,
        num_cards: parseInt(document.getElementById("prac-count").value || "6", 10),
      }),
    });
    const data = await res.json();
    renderFlashcards(data.flashcards || []);
  } finally {
    btn.disabled = false;
    btn.textContent = "🃏 Generate Flip Flashcards";
  }
}

async function loadSavedFlashcards() {
  const res = await fetch("/api/flashcards");
  const data = await res.json();
  if (data.flashcards && data.flashcards.length) {
    renderFlashcards(data.flashcards);
  }
}

function renderFlashcards(cards) {
  const grid = document.getElementById("flashcard-grid");
  const badge = document.getElementById("cards-count-badge");
  if (!grid) return;
  if (badge) badge.textContent = `${cards.length} cards`;
  if (!cards.length) return;

  grid.innerHTML = "";
  cards.forEach((c) => {
    const el = document.createElement("div");
    el.className = "flashcard";
    let flipped = false;
    let mastered = Boolean(c.mastered);

    const draw = () => {
      el.classList.toggle("flipped", flipped);
      el.innerHTML = `
        <div>
          <div class="fc-topic">${esc(c.topic)} • ${flipped ? "ANSWER" : "QUESTION"}</div>
          <div class="fc-body">${esc(flipped ? c.back : c.front)}</div>
        </div>
        <div class="fc-footer">
          <span>Click card to flip</span>
          <button type="button" class="btn btn-sm ${mastered ? "btn-accent" : "btn-secondary"}" data-toggle="${c.id}">
            ${mastered ? "✅ Mastered" : "Mark Mastered"}
          </button>
        </div>
      `;
      el.querySelector("[data-toggle]").addEventListener("click", async (ev) => {
        ev.stopPropagation();
        const r = await fetch(`/api/flashcards/${c.id}/toggle`, { method: "POST" });
        const updated = await r.json();
        mastered = Boolean(updated.mastered);
        draw();
      });
    };

    el.addEventListener("click", () => {
      flipped = !flipped;
      draw();
    });
    draw();
    grid.appendChild(el);
  });
}

/* ---------- Progress Dashboard Page ---------- */
async function loadDashboard() {
  const res = await fetch("/api/analytics");
  const data = await res.json();

  document.getElementById("kpi-quizzes").textContent = data.quizzes_taken;
  document.getElementById("kpi-avg").textContent = `${data.average_score}%`;
  document.getElementById("kpi-weak").textContent = data.weak_topics.length;
  document.getElementById("kpi-cards").textContent = `${data.flashcards_mastered} / ${data.flashcards_total}`;
  document.getElementById("kpi-docs").textContent = data.documents_count;
  document.getElementById("kpi-chunks").textContent = `${data.indexed_chunks} RAG chunks`;

  const recEl = document.getElementById("rec-list");
  recEl.innerHTML = (data.recommendations || [])
    .map(
      (r) => `
      <div class="quiz-q" style="border-left:4px solid ${r.priority === "High" ? "#dc2626" : "#0d9488"};">
        <div style="font-weight:700; margin-bottom:4px;">${esc(r.topic)} (${esc(r.subject)})</div>
        <div style="font-size:0.88rem; color:#475569;">${esc(r.action)}</div>
      </div>`
    )
    .join("");

  const tbody = document.getElementById("mastery-tbody");
  if (!data.topic_mastery.length) {
    tbody.innerHTML = `<tr><td colspan="4" style="text-align:center; color:#64748b;">Complete a quiz in Practice Arena to see topic mastery.</td></tr>`;
  } else {
    tbody.innerHTML = data.topic_mastery
      .map(
        (m) => `
        <tr>
          <td><strong>${esc(m.topic)}</strong></td>
          <td>${esc(m.subject)}</td>
          <td>${m.mastery_pct}% (${m.correct_answers}/${m.total_questions})</td>
          <td><span class="badge badge-${m.status}">${m.status.toUpperCase()}</span></td>
        </tr>`
      )
      .join("");
  }

  if (typeof Chart !== "undefined") {
    const tCtx = document.getElementById("trend-chart")?.getContext("2d");
    if (tCtx) {
      if (trendChart) trendChart.destroy();
      trendChart = new Chart(tCtx, {
        type: "line",
        data: {
          labels: data.quiz_trend.map((a, i) => `Quiz #${i + 1}`),
          datasets: [{
            label: "Quiz Score (%)",
            data: data.quiz_trend.map((a) => a.percentage),
            borderColor: "#3730a3",
            backgroundColor: "rgba(55, 48, 163, 0.12)",
            fill: true,
            tension: 0.25,
          }],
        },
        options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 100 } } },
      });
    }

    const mCtx = document.getElementById("mastery-chart")?.getContext("2d");
    if (mCtx) {
      if (masteryChart) masteryChart.destroy();
      masteryChart = new Chart(mCtx, {
        type: "bar",
        data: {
          labels: data.topic_mastery.map((m) => m.topic.slice(0, 26)),
          datasets: [{
            label: "Mastery (%)",
            data: data.topic_mastery.map((m) => m.mastery_pct),
            backgroundColor: data.topic_mastery.map((m) =>
              m.mastery_pct >= 80 ? "#15803d" : m.mastery_pct >= 70 ? "#d97706" : "#dc2626"
            ),
            borderRadius: 6,
          }],
        },
        options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, scales: { x: { min: 0, max: 100 } } },
      });
    }
  }
}

/* ---------- Boot ---------- */
document.addEventListener("DOMContentLoaded", () => {
  if (document.getElementById("library-page")) {
    refreshLLMStatus();
    fetchSyllabusAndBind("ask-subject", "ask-unit", "ask-topic");

    document.getElementById("upload-form").addEventListener("submit", handleUpload);
    document.getElementById("ask-form").addEventListener("submit", handleAsk);
    document.getElementById("summarize-btn").addEventListener("click", handleSummarize);

    document.querySelectorAll("#tutor-mode-pills .mode-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        tutorMode = btn.dataset.mode;
        document.querySelectorAll("#tutor-mode-pills .mode-pill").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
      });
    });

    const modal = document.getElementById("llm-modal");
    document.getElementById("open-llm-modal").addEventListener("click", () => modal.classList.add("open"));
    document.getElementById("close-llm-modal").addEventListener("click", () => modal.classList.remove("open"));
    document.getElementById("llm-config-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const statusEl = document.getElementById("llm-cfg-status");
      const res = await fetch("/api/llm-config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          gemini_api_key: document.getElementById("cfg-gemini-key").value,
          gemini_model: document.getElementById("cfg-gemini-model").value,
          ollama_model: document.getElementById("cfg-ollama-model").value,
        }),
      });
      const data = await res.json();
      statusEl.className = "status-banner success";
      statusEl.textContent = `Active AI Mode: ${data.active_mode} (${data.gemini_model})`;
      refreshLLMStatus();
    });
  }

  if (document.getElementById("practice-page")) {
    fetchSyllabusAndBind("prac-subject", "prac-unit", "prac-topic");
    loadSavedFlashcards();
    document.getElementById("gen-quiz-btn").addEventListener("click", handleGenerateQuiz);
    document.getElementById("submit-quiz-btn").addEventListener("click", handleSubmitQuiz);
    document.getElementById("gen-cards-btn").addEventListener("click", handleGenerateFlashcards);
  }

  if (document.getElementById("dashboard-page")) {
    loadDashboard();
  }
});