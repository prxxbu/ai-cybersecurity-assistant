const form = document.querySelector("#chat-form");
const question = document.querySelector("#question");
const conversation = document.querySelector("#conversation");
const sources = document.querySelector("#sources");
const statusEl = document.querySelector("#status");
const send = document.querySelector("#send");
const clear = document.querySelector("#clear");
let busy = false;

function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

function appendMessage(role, text, note) {
  document.querySelector("#welcome")?.remove();
  const msg = element("div", "message " + role);
  msg.append(element("div", "role", role === "user" ? "You" : "Assistant"));
  msg.append(element("div", "", text));
  if (note) msg.append(element("p", "detail", note));
  conversation.append(msg);
  conversation.scrollTop = conversation.scrollHeight;
  return msg;
}

function displaySources(items) {
  sources.replaceChildren();
  if (!items.length) {
    sources.append(element("p", "muted", "No source retrieved for this response."));
    return;
  }
  for (const item of items) {
    const card = element("article", "source-card");
    card.append(element("h3", "", item.title));
    try {
      const url = new URL(item.url);
      if (url.protocol === "https:") {
        const link = element("a", "", item.source + " ↗");
        link.href = url.href;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        card.append(link);
      }
    } catch (_) { /* do not expose malformed links */ }
    card.append(element("p", "excerpt", item.excerpt));
    card.append(element("p", "score", "Similarity: " + item.score.toFixed(3) + " (not confidence)"));
    sources.append(card);
  }
}

async function health() {
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error("Service unavailable");
    const data = await response.json();
    statusEl.textContent = data.mode === "rag" ? "● LLM RAG mode" : "● Retrieval demo";
    document.querySelector("#index-info").textContent = data.indexed_passages + " indexed references";
  } catch (_) {
    statusEl.textContent = "Service unavailable";
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const value = question.value.trim();
  if (busy || value.length < 3) return;
  busy = true;
  send.disabled = true;
  clear.disabled = true;
  question.value = "";
  appendMessage("user", value);
  const pending = appendMessage("assistant", "Retrieving guidance…");
  pending.classList.add("pending");
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: value})
    });
    if (!response.ok) throw new Error("Unable to answer right now. Check the service configuration and try again.");
    const data = await response.json();
    pending.remove();
    const label = data.mode === "rag" ? "LLM-generated answer" : data.note || data.mode;
    appendMessage("assistant", data.answer, label);
    displaySources(data.citations);
  } catch (error) {
    pending.remove();
    appendMessage("assistant", error.message);
    displaySources([]);
  } finally {
    send.disabled = false;
    clear.disabled = false;
    busy = false;
    question.focus();
  }
});

document.querySelectorAll("[data-prompt]").forEach((button) => {
  button.addEventListener("click", () => {
    question.value = button.dataset.prompt;
    question.focus();
  });
});
clear.addEventListener("click", () => {
  conversation.replaceChildren();
  const welcome = element("div", "welcome");
  welcome.id = "welcome";
  welcome.append(element("div", "welcome-icon", "◈"), element("h2", "", "What would you like to protect?"),
    element("p", "", "Ask about secure coding, account protection, incident response or common security risks."));
  conversation.append(welcome);
  sources.replaceChildren(element("p", "muted", "Sources will appear after an answer."));
  question.value = "";
  question.focus();
});
health();
