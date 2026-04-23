const state = {
  personas: [],
  threads: [],
  activeThreadId: null,
  activeThread: null,
  activeDetail: null,
  activePersonaId: null,
  composerUploads: [],
  mode: "chat",
  ollamaReady: false,
  libraryDocuments: [],
  libraryHits: [],
  libraryActiveId: null,
  pollHandle: null,
  pollThreadId: null,
  lastMessageId: 0,
};

const elements = {
  threadList: document.getElementById("threadList"),
  personaList: document.getElementById("personaList"),
  messages: document.getElementById("messages"),
  threadTitle: document.getElementById("threadTitle"),
  activePersonaLine: document.getElementById("activePersonaLine"),
  activePersonaSummary: document.getElementById("activePersonaSummary"),
  moodChip: document.getElementById("moodChip"),
  stageChip: document.getElementById("stageChip"),
  modeChip: document.getElementById("modeChip"),
  libraryBtn: document.getElementById("libraryBtn"),
  libraryDialog: document.getElementById("libraryDialog"),
  closeLibraryBtn: document.getElementById("closeLibraryBtn"),
  librarySearchInput: document.getElementById("librarySearchInput"),
  librarySearchBtn: document.getElementById("librarySearchBtn"),
  libraryClearBtn: document.getElementById("libraryClearBtn"),
  libraryList: document.getElementById("libraryList"),
  libraryDetail: document.getElementById("libraryDetail"),
  stateBox: document.getElementById("stateBox"),
  layersBox: document.getElementById("layersBox"),
  messageInput: document.getElementById("messageInput"),
  uploadTray: document.getElementById("uploadTray"),
  fileInput: document.getElementById("fileInput"),
  chatCountLabel: document.getElementById("chatCountLabel"),
  healthBanner: document.getElementById("healthBanner"),
  drawerBackdrop: document.getElementById("drawerBackdrop"),
  personaDrawer: document.getElementById("personaDrawer"),
  builderDialog: document.getElementById("builderDialog"),
  builderForm: document.getElementById("builderForm"),
  chatModeBtn: document.getElementById("chatModeBtn"),
  visionModeBtn: document.getElementById("visionModeBtn"),
};

function splitCsv(value) {
  return value
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
}

function byPersonaId(id) {
  return state.personas.find((persona) => persona.id === id) || null;
}

function formatTime(value) {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return new Intl.DateTimeFormat(undefined, {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  }).format(date);
}

function truncateText(value, limit = 220) {
  const text = String(value || "").trim();
  if (text.length <= limit) return text;
  return `${text.slice(0, limit - 3).trimEnd()}...`;
}

function appendTag(container, text) {
  const tag = document.createElement("span");
  tag.className = "tag";
  tag.textContent = text;
  container.appendChild(tag);
}

function attachmentPill(attachment) {
  const pill = document.createElement("div");
  const info = document.createElement("div");
  const title = document.createElement("strong");
  const meta = document.createElement("span");

  pill.className = "attachment-pill";
  info.className = "attachment-meta";
  title.textContent = attachment.file_name;
  meta.textContent = `${attachment.kind} • ${Math.max(1, Math.round((attachment.size || 0) / 1024))} KB`;

  info.appendChild(title);
  info.appendChild(meta);
  pill.appendChild(info);
  return pill;
}

function createMessageRow(message) {
  const row = document.createElement("div");
  const bubble = document.createElement("div");
  const meta = document.createElement("div");
  const stamp = document.createElement("span");

  row.className = `message-row ${message.role}`;
  bubble.className = `bubble ${message.role}`;
  bubble.textContent = message.content || (message.attachments?.length ? "Shared files" : "");

  if (message.attachments?.length) {
    const strip = document.createElement("div");
    strip.className = "attachment-strip";
    message.attachments.forEach((attachment) => {
      strip.appendChild(attachmentPill(attachment));
    });
    bubble.appendChild(strip);
  }

  meta.className = "message-meta";
  stamp.textContent = formatTime(message.created_at);
  meta.appendChild(stamp);

  row.appendChild(bubble);
  row.appendChild(meta);
  return row;
}

function createEmptyState(text) {
  const empty = document.createElement("div");
  empty.className = "empty-state";
  empty.textContent = text;
  return empty;
}

function renderMessages(detail, options = {}) {
  const { scrollToBottom = true } = options;
  elements.messages.innerHTML = "";

  const items = detail?.messages || [];
  state.lastMessageId = items.length ? Number(items[items.length - 1].id || 0) : 0;
  if (!items.length) {
    const opening = detail?.persona?.opening_line || "Start talking whenever you are ready.";
    const starter = {
      role: "assistant",
      content: opening,
      created_at: new Date().toISOString(),
      attachments: [],
    };
    elements.messages.appendChild(createEmptyState("No messages in this chat yet. Your next message will become the new top thread."));
    elements.messages.appendChild(createMessageRow(starter));
  } else {
    items.forEach((item) => elements.messages.appendChild(createMessageRow(item)));
  }

  if (scrollToBottom) {
    requestAnimationFrame(() => {
      elements.messages.scrollTop = elements.messages.scrollHeight;
    });
  }
}

function stopThreadPoll() {
  if (state.pollHandle) {
    clearInterval(state.pollHandle);
    state.pollHandle = null;
  }
  state.pollThreadId = null;
}

function isNearBottom() {
  const distance = elements.messages.scrollHeight - elements.messages.scrollTop - elements.messages.clientHeight;
  return distance < 90;
}

function startThreadPoll(threadId) {
  if (!threadId) return;
  if (state.pollThreadId === threadId && state.pollHandle) return;
  stopThreadPoll();
  state.pollThreadId = threadId;

  state.pollHandle = setInterval(async () => {
    if (!state.activeThreadId || state.activeThreadId !== threadId) return;

    let delta;
    try {
      delta = await fetchJson(`/api/threads/${threadId}/messages?after_id=${state.lastMessageId}`);
    } catch {
      return;
    }
    const messages = delta?.messages || [];
    if (!messages.length) {
      return;
    }

    const shouldScroll = isNearBottom();
    messages.forEach((message) => elements.messages.appendChild(createMessageRow(message)));
    state.lastMessageId = Number(messages[messages.length - 1].id || state.lastMessageId);

    if (delta.thread && state.activeDetail) {
      state.activeDetail.thread = delta.thread;
    }
    if (delta.relationship && state.activeDetail) {
      state.activeDetail.relationship = delta.relationship;
    }
    if (delta.emotion && state.activeDetail) {
      state.activeDetail.emotion = delta.emotion;
    }
    if (delta.mind && state.activeDetail) {
      state.activeDetail.mind = delta.mind;
    }
    if (delta.relationship_stage && state.activeDetail) {
      state.activeDetail.relationship_stage = delta.relationship_stage;
    }
    renderHeader(state.activeDetail);
    renderState(state.activeDetail);

    if (shouldScroll) {
      requestAnimationFrame(() => {
        elements.messages.scrollTop = elements.messages.scrollHeight;
      });
    }

    // Refresh the sidebar preview once we know something new arrived.
    loadThreads().catch(() => {});
  }, 1000);
}

function appendLayerCard(container, key, value) {
  const card = document.createElement("div");
  const title = document.createElement("h4");
  const body = document.createElement("div");

  card.className = "layer-card";
  title.textContent = key.replaceAll("_", " ");
  body.textContent = value || "Not formed yet.";

  card.appendChild(title);
  card.appendChild(body);
  container.appendChild(card);
}

function renderState(detail) {
  const relationship = detail?.relationship;
  const emotion = detail?.emotion;
  const mind = detail?.mind;

  elements.stateBox.innerHTML = "";
  if (!relationship || !emotion) {
    return;
  }

  [
    `Mood: ${emotion.mood_label}`,
    `Dominant emotion: ${emotion.dominant_emotion}`,
    `Warmth: ${relationship.warmth.toFixed(2)}`,
    `Trust: ${relationship.trust.toFixed(2)}`,
    `Depth: ${relationship.depth.toFixed(2)}`,
    `Resilience: ${relationship.resilience.toFixed(2)}`,
  ].forEach((line) => {
    const div = document.createElement("div");
    div.className = "state-line";
    div.textContent = line;
    elements.stateBox.appendChild(div);
  });

  elements.layersBox.innerHTML = "";
  const layers = mind?.relationship_layers || {};
  Object.entries(layers).forEach(([key, value]) => {
    appendLayerCard(elements.layersBox, key, value);
  });
}

function renderHeader(detail) {
  const persona = detail?.persona;
  const thread = detail?.thread;
  if (!persona || !thread) {
    elements.threadTitle.textContent = "Mochi AI";
    elements.activePersonaLine.textContent = "";
    elements.activePersonaSummary.textContent = "";
    return;
  }

  elements.threadTitle.textContent = thread.title || "New chat";
  elements.activePersonaLine.textContent = `${persona.nickname || persona.name} • ${persona.role}`;
  elements.activePersonaSummary.textContent = persona.summary || "";
  elements.moodChip.textContent = `Mood: ${detail.emotion?.mood_label || "steady"}`;
  elements.stageChip.textContent = `Stage: ${detail.relationship_stage || "stranger"}`;
  elements.modeChip.textContent = `Mode: ${state.mode}`;
}

function closeAllThreadMenus() {
  document.querySelectorAll(".thread-menu").forEach((menu) => {
    menu.classList.add("hidden");
  });
}

async function renameThread(thread) {
  const value = window.prompt("Rename this chat", thread.title || "New chat");
  if (!value) return;
  await fetchJson(`/api/threads/${thread.id}`, {
    method: "PATCH",
    body: JSON.stringify({ title: value.trim() }),
  });
  await loadThreads();
  if (state.activeThreadId === thread.id) {
    await loadThread(thread.id, { preserveComposer: true });
  }
}

async function togglePin(thread) {
  await fetchJson(`/api/threads/${thread.id}`, {
    method: "PATCH",
    body: JSON.stringify({ pinned: !thread.pinned }),
  });
  await loadThreads();
}

async function deleteThread(thread) {
  const ok = window.confirm(`Delete "${thread.title}"?`);
  if (!ok) return;
  await fetchJson(`/api/threads/${thread.id}`, { method: "DELETE" });
  const remaining = state.threads.filter((item) => item.id !== thread.id);
  state.activeThreadId = remaining[0]?.id || null;
  await loadThreads();
  if (state.activeThreadId) {
    await loadThread(state.activeThreadId);
  } else if (state.personas.length) {
    await createThreadForPersona(state.activePersonaId || state.personas[0].id);
  }
}

function renderThreadList() {
  elements.threadList.innerHTML = "";
  elements.chatCountLabel.textContent = `${state.threads.length} chats`;

  if (!state.threads.length) {
    elements.threadList.appendChild(createEmptyState("No chats yet. Start one from the persona button."));
    return;
  }

  state.threads.forEach((thread) => {
    const card = document.createElement("article");
    const header = document.createElement("div");
    const copy = document.createElement("div");
    const title = document.createElement("p");
    const subline = document.createElement("p");
    const preview = document.createElement("p");
    const stamp = document.createElement("p");
    const menuWrap = document.createElement("div");
    const trigger = document.createElement("button");
    const menu = document.createElement("div");
    const persona = byPersonaId(thread.persona_id);

    card.className = `thread-card ${thread.id === state.activeThreadId ? "active" : ""}`;
    card.style.borderLeft = `5px solid ${thread.persona_theme || persona?.visual_theme || "#cb6f4a"}`;
    card.addEventListener("click", () => loadThread(thread.id));

    header.className = "thread-card-header";
    copy.className = "thread-copy";
    title.className = "thread-title";
    subline.className = "thread-subline";
    preview.className = "thread-preview";
    stamp.className = "thread-time";
    menuWrap.className = "thread-menu-wrap";
    trigger.className = "thread-menu-trigger";
    trigger.type = "button";
    trigger.textContent = "⋯";
    trigger.addEventListener("click", (event) => {
      event.stopPropagation();
      closeAllThreadMenus();
      menu.classList.toggle("hidden");
    });

    title.textContent = thread.title || "New chat";
    subline.textContent = `${thread.persona_label || persona?.label || thread.persona_id}${thread.pinned ? " • pinned" : ""}`;
    preview.textContent = thread.preview || "No messages yet.";
    stamp.textContent = formatTime(thread.updated_at);

    menu.className = "thread-menu hidden";
    [
      {
        label: "Rename",
        handler: () => renameThread(thread),
      },
      {
        label: thread.pinned ? "Unpin" : "Pin",
        handler: () => togglePin(thread),
      },
      {
        label: "Delete",
        className: "danger",
        handler: () => deleteThread(thread),
      },
    ].forEach((item) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = `menu-action ${item.className || ""}`.trim();
      button.textContent = item.label;
      button.addEventListener("click", async (event) => {
        event.stopPropagation();
        menu.classList.add("hidden");
        await item.handler();
      });
      menu.appendChild(button);
    });

    copy.appendChild(title);
    copy.appendChild(subline);
    header.appendChild(copy);
    menuWrap.appendChild(trigger);
    menuWrap.appendChild(menu);
    header.appendChild(menuWrap);
    card.appendChild(header);
    card.appendChild(preview);
    card.appendChild(stamp);
    elements.threadList.appendChild(card);
  });
}

function renderPersonas() {
  elements.personaList.innerHTML = "";
  state.personas.forEach((persona) => {
    const card = document.createElement("button");
    const title = document.createElement("h4");
    const summary = document.createElement("p");
    const meta = document.createElement("div");

    card.className = "persona-card";
    card.type = "button";
    card.style.borderLeft = `5px solid ${persona.visual_theme || "#cb6f4a"}`;
    title.textContent = persona.label;
    summary.textContent = persona.summary || "No summary yet.";
    meta.className = "persona-meta";
    appendTag(meta, persona.source_type);
    appendTag(meta, persona.role);
    appendTag(meta, `${persona.thread_count || 0} chats`);

    card.appendChild(title);
    card.appendChild(summary);
    card.appendChild(meta);
    card.addEventListener("click", async () => {
      await createThreadForPersona(persona.id);
      closePersonaDrawer();
    });
    elements.personaList.appendChild(card);
  });
}

function renderUploadTray() {
  elements.uploadTray.innerHTML = "";
  state.composerUploads.forEach((upload, index) => {
    const pill = document.createElement("div");
    const body = document.createElement("div");
    const title = document.createElement("strong");
    const meta = document.createElement("span");
    const remove = document.createElement("button");

    pill.className = "upload-pill";
    body.className = "upload-pill-body";
    title.textContent = upload.file_name;
    meta.textContent = `${upload.mime_type || "file"} • ${Math.max(1, Math.round((upload.size || 0) / 1024))} KB`;
    remove.className = "upload-pill-remove";
    remove.type = "button";
    remove.textContent = "×";
    remove.addEventListener("click", () => {
      state.composerUploads.splice(index, 1);
      renderUploadTray();
    });

    body.appendChild(title);
    body.appendChild(meta);
    pill.appendChild(body);
    pill.appendChild(remove);
    elements.uploadTray.appendChild(pill);
  });
}

function setMode(mode) {
  state.mode = mode;
  elements.chatModeBtn.classList.toggle("active", mode === "chat");
  elements.visionModeBtn.classList.toggle("active", mode === "vision");
  elements.modeChip.textContent = `Mode: ${mode}`;
}

function openPersonaDrawer() {
  elements.drawerBackdrop.classList.remove("hidden");
  elements.personaDrawer.classList.add("open");
  elements.personaDrawer.setAttribute("aria-hidden", "false");
}

function closePersonaDrawer() {
  elements.drawerBackdrop.classList.add("hidden");
  elements.personaDrawer.classList.remove("open");
  elements.personaDrawer.setAttribute("aria-hidden", "true");
}

function renderLibraryDocuments() {
  elements.libraryList.innerHTML = "";
  if (!state.libraryDocuments.length) {
    elements.libraryList.appendChild(createEmptyState("No archived chapters yet."));
    return;
  }

  state.libraryDocuments.forEach((doc) => {
    const item = document.createElement("button");
    const title = document.createElement("h4");
    const subtitle = document.createElement("p");
    const meta = document.createElement("div");

    item.type = "button";
    item.className = `library-item ${doc.id === state.libraryActiveId ? "active" : ""}`.trim();
    title.textContent = doc.title || "Untitled chapter";
    subtitle.textContent = truncateText(doc.file_name || doc.source_kind || "", 120);
    meta.className = "library-meta";
    appendTag(meta, `${doc.word_count || 0} words`);
    appendTag(meta, formatTime(doc.created_at));

    item.appendChild(title);
    if (subtitle.textContent) item.appendChild(subtitle);
    item.appendChild(meta);
    item.addEventListener("click", async () => {
      await loadLibraryDocument(doc.id);
    });
    elements.libraryList.appendChild(item);
  });
}

function renderLibraryHits() {
  elements.libraryList.innerHTML = "";
  if (!state.libraryHits.length) {
    elements.libraryList.appendChild(createEmptyState("No matches. Try a different query."));
    return;
  }

  state.libraryHits.forEach((hit) => {
    const item = document.createElement("button");
    const title = document.createElement("h4");
    const subtitle = document.createElement("p");
    const meta = document.createElement("div");
    const hitTitle = hit.meta?.title || "Matched passage";

    item.type = "button";
    item.className = `library-item ${hit.document_id === state.libraryActiveId ? "active" : ""}`.trim();
    title.textContent = truncateText(hitTitle, 120);
    subtitle.textContent = truncateText(hit.content || "", 180);
    meta.className = "library-meta";
    appendTag(meta, `chunk ${Number(hit.chunk_index || 0) + 1}`);
    appendTag(meta, formatTime(hit.created_at));

    item.appendChild(title);
    item.appendChild(subtitle);
    item.appendChild(meta);
    item.addEventListener("click", async () => {
      await loadLibraryDocument(hit.document_id, { highlight: hit.content || "" });
    });
    elements.libraryList.appendChild(item);
  });
}

function renderLibraryDetail(document, notes, source, options = {}) {
  const highlight = options.highlight || "";
  elements.libraryDetail.innerHTML = "";

  if (!document) {
    elements.libraryDetail.appendChild(createEmptyState("Pick a chapter to preview it here."));
    return;
  }

  const header = document.createElement("div");
  const title = document.createElement("h4");
  const meta = document.createElement("p");
  const tags = document.createElement("div");

  header.className = "library-detail-head";
  title.textContent = document.title || "Untitled chapter";
  meta.className = "muted";
  meta.textContent = [
    document.file_name || document.source_kind || "story",
    `${document.word_count || 0} words`,
    formatTime(document.created_at),
  ]
    .filter(Boolean)
    .join(" | ");

  tags.className = "library-meta";
  appendTag(tags, document.source_kind || "story");
  if (document.meta?.attachment_kind) appendTag(tags, document.meta.attachment_kind);

  header.appendChild(title);
  header.appendChild(meta);
  header.appendChild(tags);
  elements.libraryDetail.appendChild(header);

  if (highlight) {
    const hitLabel = document.createElement("p");
    hitLabel.className = "eyebrow";
    hitLabel.textContent = "Matched passage";
    const hitBlock = document.createElement("pre");
    hitBlock.textContent = truncateText(highlight, 1400);
    elements.libraryDetail.appendChild(hitLabel);
    elements.libraryDetail.appendChild(hitBlock);
  }

  const notesLabel = document.createElement("p");
  notesLabel.className = "eyebrow";
  notesLabel.textContent = "Chapter notes";
  const notesBlock = document.createElement("pre");
  notesBlock.textContent = notes?.text?.trim() || "No notes have been generated yet.";

  elements.libraryDetail.appendChild(notesLabel);
  elements.libraryDetail.appendChild(notesBlock);

  const sourceLabel = document.createElement("p");
  sourceLabel.className = "eyebrow";
  sourceLabel.textContent = source?.truncated ? "Source (preview)" : "Source";
  const sourceBlock = document.createElement("pre");
  sourceBlock.textContent = source?.text?.trim() || "Source text not available.";

  elements.libraryDetail.appendChild(sourceLabel);
  elements.libraryDetail.appendChild(sourceBlock);
}

async function loadLibraryDocuments() {
  if (!state.activeThreadId) return;
  const result = await fetchJson(`/api/story/documents?thread_id=${encodeURIComponent(state.activeThreadId)}`);
  state.libraryDocuments = result.documents || [];
  state.libraryHits = [];
  state.libraryActiveId = null;
  renderLibraryDocuments();
  renderLibraryDetail(null);
}

async function loadLibraryDocument(documentId, options = {}) {
  if (!documentId) return;
  state.libraryActiveId = documentId;
  if (state.libraryHits.length) {
    renderLibraryHits();
  } else {
    renderLibraryDocuments();
  }

  elements.libraryDetail.innerHTML = "";
  elements.libraryDetail.appendChild(createEmptyState("Loading chapter..."));

  const result = await fetchJson(`/api/story/documents/${encodeURIComponent(documentId)}?include_source=1&max_chars=60000`);
  renderLibraryDetail(result.document, result.notes, result.source, options);
}

async function runLibrarySearch() {
  if (!state.activeThreadId) return;
  const query = (elements.librarySearchInput.value || "").trim();
  if (!query) {
    await loadLibraryDocuments();
    return;
  }

  elements.libraryList.innerHTML = "";
  elements.libraryList.appendChild(createEmptyState("Searching..."));
  const result = await fetchJson(
    `/api/story/search?thread_id=${encodeURIComponent(state.activeThreadId)}&q=${encodeURIComponent(query)}&limit=16`
  );
  state.libraryHits = result.hits || [];
  state.libraryDocuments = [];
  state.libraryActiveId = null;
  renderLibraryHits();
  renderLibraryDetail(null);
}

function openLibraryDialog() {
  if (!state.activeThreadId) {
    window.alert("Open a chat first, then try the Library again.");
    return;
  }
  elements.librarySearchInput.value = "";
  elements.libraryDialog.showModal();
  loadLibraryDocuments().catch((error) => {
    elements.libraryList.innerHTML = "";
    elements.libraryList.appendChild(createEmptyState(`Library error: ${error.message}`));
    renderLibraryDetail(null);
  });
}

function closeLibraryDialog() {
  if (elements.libraryDialog.open) {
    elements.libraryDialog.close();
  }
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, {
    headers: {
      ...(options.body ? { "Content-Type": "application/json" } : {}),
      ...(options.headers || {}),
    },
    ...options,
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || response.statusText);
  }

  return response.json();
}

async function loadHealth() {
  const health = await fetchJson("/api/health");
  state.ollamaReady = Boolean(health.ollama);
  if (!state.ollamaReady) {
    elements.healthBanner.textContent = `Ollama is offline. Mochi is ready, but chat will use the fallback reply until ${health.models.chat} or ${health.models.vision} is reachable at your Ollama URL.`;
    elements.healthBanner.classList.remove("hidden");
  } else {
    elements.healthBanner.classList.add("hidden");
  }
}

async function loadPersonas() {
  state.personas = await fetchJson("/api/personas");
  renderPersonas();
}

async function loadThreads() {
  state.threads = await fetchJson("/api/threads");
  renderThreadList();
}

async function loadThread(threadId, options = {}) {
  const { preserveComposer = false, scrollToBottom = true } = options;
  state.activeThreadId = threadId;
  state.activeDetail = await fetchJson(`/api/threads/${threadId}`);
  state.activeThread = state.activeDetail.thread;
  state.activePersonaId = state.activeDetail.persona.id;

  renderThreadList();
  renderHeader(state.activeDetail);
  renderState(state.activeDetail);
  renderMessages(state.activeDetail, { scrollToBottom });

  if (!preserveComposer) {
    state.composerUploads = [];
    renderUploadTray();
  }

  startThreadPoll(threadId);
}

async function createThreadForPersona(personaId) {
  const result = await fetchJson("/api/threads", {
    method: "POST",
    body: JSON.stringify({ persona_id: personaId, title: "New chat" }),
  });
  state.activeThreadId = result.thread.id;
  state.activePersonaId = personaId;
  await loadThreads();
  await loadThread(result.thread.id);
}

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error || new Error("Failed to read file"));
    reader.readAsDataURL(file);
  });
}

async function handleFilePick(event) {
  const selected = Array.from(event.target.files || []);
  if (!selected.length) return;

  const uploads = await Promise.all(
    selected.map(async (file) => ({
      file_name: file.name,
      mime_type: file.type || "application/octet-stream",
      size: file.size,
      content_base64: await readFileAsDataUrl(file),
    }))
  );

  state.composerUploads.push(...uploads);
  if (uploads.some((item) => item.mime_type.startsWith("image/"))) {
    setMode("vision");
  }
  renderUploadTray();
  elements.fileInput.value = "";
}

async function sendMessage(event) {
  event.preventDefault();
  const content = elements.messageInput.value.trim();
  if (!content && !state.composerUploads.length) return;

  if (!state.activeThreadId) {
    const fallbackPersona = state.activePersonaId || state.personas[0]?.id;
    if (!fallbackPersona) return;
    await createThreadForPersona(fallbackPersona);
  }

  const optimisticUser = {
    role: "user",
    content,
    attachments: state.composerUploads.map((upload) => ({
      file_name: upload.file_name,
      kind: upload.mime_type.startsWith("image/") ? "image" : "file",
      size: upload.size,
    })),
    created_at: new Date().toISOString(),
  };
  const loading = {
    role: "assistant",
    content: "Thinking...",
    attachments: [],
    created_at: new Date().toISOString(),
  };

  elements.messages.appendChild(createMessageRow(optimisticUser));
  elements.messages.appendChild(createMessageRow(loading));
  elements.messages.scrollTop = elements.messages.scrollHeight;

  const payload = {
    thread_id: state.activeThreadId,
    persona_id: state.activePersonaId,
    message: content,
    user_id: "local-user",
    mode: state.mode,
    uploads: state.composerUploads,
  };

  try {
    await fetchJson("/api/chat", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    elements.messageInput.value = "";
    state.composerUploads = [];
    renderUploadTray();
    await loadThreads();
    await loadThread(state.activeThreadId, { preserveComposer: true, scrollToBottom: true });
  } catch (error) {
    await loadThread(state.activeThreadId, { preserveComposer: true, scrollToBottom: true });
    elements.messages.appendChild(
      createMessageRow({
        role: "assistant",
        content: `Error: ${error.message}`,
        attachments: [],
        created_at: new Date().toISOString(),
      })
    );
    elements.messages.scrollTop = elements.messages.scrollHeight;
  }
}

async function createPersona(event) {
  event.preventDefault();
  const form = new FormData(elements.builderForm);
  const payload = {
    name: form.get("name"),
    full_name: form.get("full_name"),
    nickname: form.get("nickname"),
    age: Number(form.get("age") || 21),
    role: form.get("role"),
    summary: form.get("summary"),
    backstory: form.get("backstory"),
    tone: form.get("tone"),
    style_traits: splitCsv(form.get("style_traits") || ""),
    hobbies: splitCsv(form.get("hobbies") || ""),
    quirks: splitCsv(form.get("quirks") || ""),
    inner_world: form.get("inner_world"),
    opening_line: form.get("opening_line"),
    system_rules: splitCsv(form.get("system_rules") || ""),
    visual_theme: form.get("visual_theme") || "#cb6f4a",
    trainable: true,
  };

  const result = await fetchJson("/api/personas", {
    method: "POST",
    body: JSON.stringify(payload),
  });

  elements.builderForm.reset();
  elements.builderDialog.close();
  await loadPersonas();
  await createThreadForPersona(result.persona.id);
}

async function bootstrap() {
  await Promise.all([loadHealth(), loadPersonas()]);
  await loadThreads();

  if (!state.threads.length) {
    const firstPersona = state.personas[0];
    if (firstPersona) {
      await createThreadForPersona(firstPersona.id);
    }
    return;
  }

  const initialThread = state.activeThreadId || state.threads[0].id;
  await loadThread(initialThread);
}

document.addEventListener("click", () => closeAllThreadMenus());
document.getElementById("chatForm").addEventListener("submit", sendMessage);
document.getElementById("refreshImportBtn").addEventListener("click", async () => {
  await fetchJson("/api/import-personas", { method: "POST" });
  await loadPersonas();
});
document.getElementById("newChatBtn").addEventListener("click", async () => {
  const personaId = state.activePersonaId || state.personas[0]?.id;
  if (!personaId) return;
  await createThreadForPersona(personaId);
});
document.getElementById("personaToggleBtn").addEventListener("click", openPersonaDrawer);
document.getElementById("closeDrawerBtn").addEventListener("click", closePersonaDrawer);
elements.drawerBackdrop.addEventListener("click", closePersonaDrawer);
elements.libraryBtn.addEventListener("click", openLibraryDialog);
elements.closeLibraryBtn.addEventListener("click", closeLibraryDialog);
elements.librarySearchBtn.addEventListener("click", () => runLibrarySearch().catch(() => {}));
elements.libraryClearBtn.addEventListener("click", () => {
  elements.librarySearchInput.value = "";
  loadLibraryDocuments().catch(() => {});
});
elements.librarySearchInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    runLibrarySearch().catch(() => {});
  }
});
document.getElementById("openBuilderBtn").addEventListener("click", () => {
  closePersonaDrawer();
  elements.builderDialog.showModal();
});
document.getElementById("closeBuilderBtn").addEventListener("click", () => elements.builderDialog.close());
elements.builderForm.addEventListener("submit", createPersona);
elements.fileInput.addEventListener("change", handleFilePick);
elements.chatModeBtn.addEventListener("click", () => setMode("chat"));
elements.visionModeBtn.addEventListener("click", () => setMode("vision"));

bootstrap().catch((error) => {
  elements.threadTitle.textContent = "Startup error";
  elements.activePersonaLine.textContent = "";
  elements.activePersonaSummary.textContent = error.message;
});
