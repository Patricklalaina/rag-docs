// RAG-Docs chat UI. Plain ES module, no build step: served as-is by FastAPI.
// Conversations live in this browser (localStorage); documents live on the server.

const $ = (sel) => document.querySelector(sel);
const STORE_KEY = "ragdocs_conversations";
const ACTIVE_KEY = "ragdocs_active";
const API_KEY_KEY = "ragdocs_api_key";
const THEME_KEY = "ragdocs_theme";
const HISTORY_TURNS = 6;

const SUGGESTIONS = [
  "Résume les documents disponibles",
  "Quels sont les points clés ?",
  "Quelles étapes sont décrites ?",
];

const ICONS = {
  trash: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6"/></svg>',
  copy: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>',
  check: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 6 9 17l-5-5"/></svg>',
};

// ── Storage (wrapped: localStorage can be unavailable or full) ─────────────
const storage = {
  get(key, fallback) {
    try {
      const v = localStorage.getItem(key);
      return v === null ? fallback : JSON.parse(v);
    } catch {
      return fallback;
    }
  },
  set(key, value) {
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch {
      /* private mode or quota: keep working in memory */
    }
  },
};

const state = {
  conversations: storage.get(STORE_KEY, []),
  activeId: storage.get(ACTIVE_KEY, null),
  docs: [],
  sending: false,
};

const active = () => state.conversations.find((c) => c.id === state.activeId) || null;
const save = () => {
  storage.set(STORE_KEY, state.conversations.slice(0, 50));
  storage.set(ACTIVE_KEY, state.activeId);
};

// ── Text helpers ────────────────────────────────────────────────────────────
const escapeHtml = (s) =>
  s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

/** Minimal Markdown for answers: paragraphs, lists, **bold**, `code`, [n] citations.
 *  Text is escaped first, so the model can't inject HTML. */
function renderAnswer(text, sourceCount) {
  const inline = (s) =>
    escapeHtml(s)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\[(\d{1,2})\]/g, (m, n) =>
        Number(n) >= 1 && Number(n) <= sourceCount
          ? `<button type="button" class="cite" data-ref="${n}" aria-label="Voir la source ${n}">${n}</button>`
          : m,
      );

  const blocks = text.trim().split(/\n{2,}/);
  return blocks
    .map((block) => {
      const lines = block.split("\n");
      const bullet = /^\s*(?:[-*•→]|\d+[.)])\s+/;
      if (lines.every((l) => bullet.test(l))) {
        const ordered = /^\s*\d/.test(lines[0]);
        const items = lines.map((l) => `<li>${inline(l.replace(bullet, ""))}</li>`).join("");
        return ordered ? `<ol>${items}</ol>` : `<ul>${items}</ul>`;
      }
      return `<p>${lines.map(inline).join("<br>")}</p>`;
    })
    .join("");
}

const plural = (n, one, many) => `${n} ${n > 1 ? many : one}`;
const fmtDate = (iso) =>
  new Date(iso).toLocaleDateString("fr-FR", { day: "numeric", month: "short", year: "numeric" });

// ── API ─────────────────────────────────────────────────────────────────────
async function api(path, options = {}) {
  const res = await fetch(path, options);
  let body = null;
  try {
    body = await res.json();
  } catch {
    /* empty body (204) */
  }
  if (!res.ok) {
    const err = new Error((body && body.detail) || `Erreur ${res.status}`);
    err.status = res.status;
    throw err;
  }
  return body;
}

// ── Sidebar ─────────────────────────────────────────────────────────────────
function renderSidebar() {
  const nav = $("#conversations");
  nav.innerHTML = "";
  if (state.conversations.length === 0) {
    nav.innerHTML = '<p class="conv-empty">Vos discussions apparaîtront ici.</p>';
    return;
  }
  for (const c of state.conversations) {
    const row = document.createElement("div");
    row.className = "conv" + (c.id === state.activeId ? " active" : "");

    const link = document.createElement("a");
    link.href = "#";
    link.textContent = c.title;
    if (c.id === state.activeId) link.setAttribute("aria-current", "page");
    link.addEventListener("click", (e) => {
      e.preventDefault();
      openConversation(c.id);
      closeSidebar();
    });

    const del = document.createElement("button");
    del.type = "button";
    del.className = "conv-del";
    del.innerHTML = ICONS.trash;
    del.setAttribute("aria-label", `Supprimer « ${c.title} »`);
    del.addEventListener("click", () => deleteConversation(c.id));

    row.append(link, del);
    nav.append(row);
  }
}

function openConversation(id) {
  state.activeId = id;
  save();
  render();
}

function newConversation() {
  state.activeId = null;
  save();
  render();
  closeSidebar();
  $("#question").focus();
}

function deleteConversation(id) {
  state.conversations = state.conversations.filter((c) => c.id !== id);
  if (state.activeId === id) state.activeId = null;
  save();
  render();
}

// ── Thread ──────────────────────────────────────────────────────────────────
function renderThread() {
  const thread = $("#thread");
  const conv = active();
  thread.innerHTML = "";
  $("#chat-title").textContent = conv ? conv.title : "Nouvelle discussion";

  if (!conv || conv.messages.length === 0) {
    const empty = $("#tpl-empty").content.cloneNode(true);
    const box = empty.querySelector("#suggestions");
    for (const s of SUGGESTIONS) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "suggestion";
      b.textContent = s;
      b.addEventListener("click", () => ask(s));
      box.append(b);
    }
    empty.querySelector("#no-docs").hidden = state.docs.length > 0;
    empty.querySelector("[data-open-docs]").addEventListener("click", openDrawer);
    thread.append(empty);
    return;
  }

  conv.messages.forEach((m, i) => thread.append(renderMessage(m, i)));
  if (state.sending) thread.append(typingIndicator());
  thread.scrollTop = thread.scrollHeight;
}

function renderMessage(m, index) {
  const row = document.createElement("div");
  row.className = `msg ${m.role}`;

  if (m.role === "user") {
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = m.content;
    row.append(bubble);
    return row;
  }

  const avatar = document.createElement("span");
  avatar.className = "logo avatar";
  avatar.setAttribute("aria-hidden", "true");
  avatar.textContent = "RD";

  const body = document.createElement("div");
  body.className = "answer";

  if (m.error) {
    const box = document.createElement("div");
    box.className = "error-box";
    box.innerHTML = `<span>${escapeHtml(m.content)}</span>`;
    const retry = document.createElement("button");
    retry.type = "button";
    retry.textContent = "Réessayer";
    retry.addEventListener("click", () => retryFrom(index));
    box.append(retry);
    body.append(box);
    row.append(avatar, body);
    return row;
  }

  const sources = m.sources || [];
  const text = document.createElement("div");
  text.innerHTML = renderAnswer(m.content, sources.length);
  body.append(text);

  if (sources.length) body.append(renderSources(sources, text));

  const actions = document.createElement("div");
  actions.className = "msg-actions";
  const copy = document.createElement("button");
  copy.type = "button";
  copy.className = "icon-btn";
  copy.innerHTML = ICONS.copy;
  copy.setAttribute("aria-label", "Copier la réponse");
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(m.content);
      copy.innerHTML = ICONS.check;
      copy.setAttribute("aria-label", "Réponse copiée");
      setTimeout(() => {
        copy.innerHTML = ICONS.copy;
        copy.setAttribute("aria-label", "Copier la réponse");
      }, 1500);
    } catch {
      /* clipboard blocked: nothing to do */
    }
  });
  actions.append(copy);
  body.append(actions);

  row.append(avatar, body);
  return row;
}

function renderSources(sources, textEl) {
  const wrap = document.createElement("div");
  wrap.className = "sources";
  wrap.innerHTML = '<p class="sources-title">Sources</p>';
  const chips = document.createElement("div");
  chips.className = "source-chips";
  const panel = document.createElement("div");
  wrap.append(chips, panel);

  const show = (src, chip, flash) => {
    const open = chip.getAttribute("aria-expanded") === "true";
    chips.querySelectorAll(".source-chip").forEach((c) => c.setAttribute("aria-expanded", "false"));
    panel.innerHTML = "";
    if (open && !flash) return;
    chip.setAttribute("aria-expanded", "true");
    const ex = document.createElement("div");
    ex.className = "excerpt" + (flash ? " flash" : "");
    ex.innerHTML =
      `<p class="excerpt-meta">[${src.ref}] ${escapeHtml(src.filename)}, partie ${src.chunk_index + 1}</p>` +
      escapeHtml(src.excerpt) +
      (src.excerpt.length >= 400 ? "…" : "");
    panel.append(ex);
    if (flash) ex.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };

  for (const src of sources) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "source-chip";
    chip.setAttribute("aria-expanded", "false");
    chip.title = `Pertinence : ${Math.round(src.score * 100)} %`;
    chip.innerHTML =
      `<span class="n">${src.ref}</span>` +
      `<span class="name">${escapeHtml(src.filename)}</span>` +
      `<span class="muted">p. ${src.chunk_index + 1}</span>`;
    chip.addEventListener("click", () => show(src, chip, false));
    chips.append(chip);
  }

  // Clicking a [n] in the answer opens that source.
  textEl.addEventListener("click", (e) => {
    const cite = e.target.closest(".cite");
    if (!cite) return;
    const i = Number(cite.dataset.ref) - 1;
    show(sources[i], chips.children[i], true);
  });
  return wrap;
}

function typingIndicator() {
  const row = document.createElement("div");
  row.className = "msg assistant";
  row.innerHTML =
    '<span class="logo avatar" aria-hidden="true">RD</span>' +
    '<div class="answer"><span class="typing" aria-label="Recherche en cours"><span></span><span></span><span></span></span></div>';
  return row;
}

// ── Asking ──────────────────────────────────────────────────────────────────
async function ask(question) {
  question = question.trim();
  if (!question || state.sending) return;

  let conv = active();
  if (!conv) {
    conv = {
      id: crypto.randomUUID ? crypto.randomUUID() : String(Date.now()),
      title: question.length > 48 ? question.slice(0, 47) + "…" : question,
      messages: [],
    };
    state.conversations.unshift(conv);
    state.activeId = conv.id;
  } else {
    // Most recent conversation first.
    state.conversations = [conv, ...state.conversations.filter((c) => c.id !== conv.id)];
  }

  const history = conv.messages
    .filter((m) => !m.error)
    .slice(-HISTORY_TURNS)
    .map((m) => ({ role: m.role, content: m.content.slice(0, 4000) }));

  conv.messages.push({ role: "user", content: question });
  state.sending = true;
  save();
  render();

  try {
    const res = await api("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history }),
    });
    conv.messages.push({ role: "assistant", content: res.answer, sources: res.sources });
  } catch (err) {
    const msg =
      err.status === 429
        ? "Trop de questions d'affilée. Attendez une minute puis réessayez."
        : err.status === 503
          ? err.message
          : err.status
            ? "Le modèle n'a pas pu répondre. Réessayez dans un instant."
            : "Le serveur ne répond pas. S'il était en veille, il redémarre : réessayez dans une minute.";
    conv.messages.push({ role: "assistant", content: msg, error: true });
  } finally {
    state.sending = false;
    save();
    render();
  }
}

function retryFrom(errorIndex) {
  const conv = active();
  const question = conv.messages[errorIndex - 1]?.content;
  conv.messages.splice(errorIndex - 1, 2); // drop the failed question and its error
  save();
  if (question) ask(question);
}

// ── Documents ───────────────────────────────────────────────────────────────
async function loadDocuments() {
  try {
    state.docs = await api("/documents");
  } catch {
    state.docs = [];
  }
  renderDocs();
}

function renderDocs() {
  const n = state.docs.length;
  $("#doc-count").textContent = n;
  $("#docs-chip-label").textContent = plural(n, "document", "documents");

  const list = $("#doc-list");
  list.innerHTML = "";
  if (n === 0) {
    list.innerHTML = '<li class="doc-empty">Aucun document indexé.</li>';
  }
  for (const d of state.docs) {
    const li = document.createElement("li");
    li.className = "doc";
    const ext = d.filename.includes(".") ? d.filename.split(".").pop().slice(0, 4) : "doc";
    li.innerHTML =
      `<span class="ext" aria-hidden="true">${escapeHtml(ext)}</span>` +
      `<div class="doc-info"><p class="doc-name" style="margin:0">${escapeHtml(d.filename)}</p>` +
      `<p class="doc-meta" style="margin:0">${plural(d.chunk_count, "passage", "passages")}, ajouté le ${fmtDate(d.created_at)}</p></div>`;

    const del = document.createElement("button");
    del.type = "button";
    del.className = "icon-btn del";
    del.innerHTML = ICONS.trash;
    del.setAttribute("aria-label", `Supprimer ${d.filename}`);
    del.addEventListener("click", () => {
      if (!del.classList.contains("confirm")) {
        del.classList.add("confirm");
        del.textContent = "Supprimer ?";
        setTimeout(() => {
          del.classList.remove("confirm");
          del.innerHTML = ICONS.trash;
        }, 3000);
        return;
      }
      deleteDocument(d);
    });
    li.append(del);
    list.append(li);
  }

  // The empty state shows a call to action when there is nothing to search.
  const noDocs = document.querySelector("#no-docs");
  if (noDocs) noDocs.hidden = n > 0;
}

function apiKey() {
  return storage.get(API_KEY_KEY, "") || "";
}

function setStatus(text, kind) {
  const el = $("#upload-status");
  el.textContent = text;
  el.className = "small " + (kind || "");
}

async function uploadFiles(files) {
  if (!files.length) return;
  if (!apiKey()) {
    setStatus("Enregistrez d'abord la clé d'administration.", "err");
    $("#api-key").focus();
    return;
  }
  const form = new FormData();
  for (const f of files) form.append("files", f);
  setStatus(`Indexation de ${plural(files.length, "fichier", "fichiers")}…`);
  try {
    const res = await api("/documents", { method: "POST", headers: { "X-API-Key": apiKey() }, body: form });
    const chunks = res.documents.reduce((s, d) => s + d.chunk_count, 0);
    setStatus(`${plural(res.documents.length, "document ajouté", "documents ajoutés")} (${plural(chunks, "passage", "passages")}).`, "ok");
    await loadDocuments();
    if (!active()) renderThread();
  } catch (err) {
    setStatus(
      err.status === 401 ? "Clé d'administration incorrecte." : err.message || "L'envoi a échoué. Réessayez.",
      "err",
    );
  }
}

async function deleteDocument(doc) {
  try {
    await api(`/documents/${encodeURIComponent(doc.id)}`, { method: "DELETE", headers: { "X-API-Key": apiKey() } });
    setStatus(`« ${doc.filename} » supprimé.`, "ok");
  } catch (err) {
    setStatus(err.status === 401 ? "Clé d'administration incorrecte." : err.message, "err");
  }
  await loadDocuments();
}

// ── Panels ──────────────────────────────────────────────────────────────────
let lastFocus = null;

function openDrawer() {
  lastFocus = document.activeElement;
  const d = $("#drawer");
  d.classList.add("open");
  d.setAttribute("aria-hidden", "false");
  $("#scrim").hidden = false;
  closeSidebar(true);
  $("#close-docs").focus();
  loadDocuments();
}

function closeDrawer() {
  const d = $("#drawer");
  if (!d.classList.contains("open")) return;
  d.classList.remove("open");
  d.setAttribute("aria-hidden", "true");
  if (!$("#sidebar").classList.contains("open")) $("#scrim").hidden = true;
  lastFocus?.focus();
}

function openSidebar() {
  $("#sidebar").classList.add("open");
  $("#scrim").hidden = false;
}

function closeSidebar(keepScrim) {
  $("#sidebar").classList.remove("open");
  if (!keepScrim && !$("#drawer").classList.contains("open")) $("#scrim").hidden = true;
}

// ── Theme ───────────────────────────────────────────────────────────────────
function syncThemeLabel() {
  $("#theme-label").textContent = document.documentElement.classList.contains("dark") ? "Mode clair" : "Mode sombre";
}

// ── Wiring ──────────────────────────────────────────────────────────────────
function render() {
  renderSidebar();
  renderThread();
  $("#send").disabled = state.sending || !$("#question").value.trim();
}

function init() {
  const input = $("#question");
  const autosize = () => {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 200) + "px";
    $("#send").disabled = state.sending || !input.value.trim();
  };
  input.addEventListener("input", autosize);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      $("#composer").requestSubmit();
    }
  });
  $("#composer").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = input.value;
    input.value = "";
    autosize();
    ask(q);
  });

  $("#new-chat").addEventListener("click", newConversation);
  $("#open-docs").addEventListener("click", openDrawer);
  $("#docs-chip").addEventListener("click", openDrawer);
  $("#close-docs").addEventListener("click", closeDrawer);
  $("#open-sidebar").addEventListener("click", openSidebar);
  $("#close-sidebar").addEventListener("click", () => closeSidebar());
  $("#scrim").addEventListener("click", () => {
    closeDrawer();
    closeSidebar();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeDrawer();
      closeSidebar();
    }
  });

  $("#theme-toggle").addEventListener("click", () => {
    const dark = document.documentElement.classList.toggle("dark");
    storage.set(THEME_KEY, dark ? "dark" : "light");
    syncThemeLabel();
  });
  syncThemeLabel();

  // Admin key
  const keyInput = $("#api-key");
  keyInput.value = apiKey();
  $("#save-key").addEventListener("click", () => {
    storage.set(API_KEY_KEY, keyInput.value.trim());
    $("#key-status").textContent = keyInput.value.trim()
      ? "Clé enregistrée dans ce navigateur."
      : "Clé effacée. Les ajouts et suppressions sont désactivés.";
  });

  // Upload: picker + drag and drop
  const drop = $("#dropzone");
  $("#files").addEventListener("change", (e) => {
    uploadFiles([...e.target.files]);
    e.target.value = "";
  });
  ["dragenter", "dragover"].forEach((t) =>
    drop.addEventListener(t, (e) => {
      e.preventDefault();
      drop.classList.add("over");
    }),
  );
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    uploadFiles([...e.dataTransfer.files]);
  });

  // A stale active id (deleted conversation) falls back to a new chat.
  if (!active()) state.activeId = null;
  render();
  loadDocuments().then(() => !active() && renderThread());
  api("/health")
    .then((h) => ($("#version").textContent = `Version ${String(h.version).slice(0, 7)}`))
    .catch(() => {});
}

init();
