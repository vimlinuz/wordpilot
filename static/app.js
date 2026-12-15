const writer = document.getElementById("writer");
const status = document.getElementById("status");
const topK = 5;
let temperature = 0.8;
let suggestions = [];
let index = 0;
let timer = null;
let controller = null;
let statusTimer = null;

if (writer.contentEditable !== "plaintext-only") {
  writer.contentEditable = "true";
}

function flash(message) {
  status.textContent = message;
  status.classList.add("show");
  clearTimeout(statusTimer);
  statusTimer = setTimeout(() => status.classList.remove("show"), 1200);
}

function stripGhost() {
  const ghost = document.getElementById("ghost");
  if (ghost && ghost.parentNode === writer) ghost.remove();
}

function completionSuffix(token, partial) {
  return token.length > partial.length ? token.slice(partial.length) : "";
}

function textBeforeCaret() {
  stripGhost();
  const selection = window.getSelection();
  if (!selection || !selection.rangeCount) return writer.innerText;
  const range = selection.getRangeAt(0);
  if (!writer.contains(range.endContainer)) return writer.innerText;
  const before = range.cloneRange();
  before.selectNodeContents(writer);
  before.setEnd(range.endContainer, range.endOffset);
  return before.toString();
}

function renderGhost() {
  stripGhost();
  if (!suggestions.length) return;
  const { completion, next } = suggestions[index];
  const text = [completion, next].filter(Boolean).join(" ");
  if (!text) return;
  const ghost = document.createElement("span");
  ghost.id = "ghost";
  ghost.className = "ghost";
  ghost.contentEditable = "false";
  ghost.textContent = text;
  writer.appendChild(ghost);
}

function insertAtCaret(text) {
  const selection = window.getSelection();
  if (!selection || !selection.rangeCount) {
    writer.appendChild(document.createTextNode(text));
    return;
  }
  const range = selection.getRangeAt(0);
  range.deleteContents();
  const node = document.createTextNode(text);
  range.insertNode(node);
  range.setStartAfter(node);
  range.collapse(true);
  selection.removeAllRanges();
  selection.addRange(range);
}

function schedulePrediction() {
  clearTimeout(timer);
  if (controller) controller.abort();
  suggestions = [];
  index = 0;
  stripGhost();
  timer = setTimeout(fetchPrediction, 500);
}

async function fetchPrediction() {
  const context = textBeforeCaret();
  controller = new AbortController();
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ context, temperature, top_k: topK }),
      signal: controller.signal,
    });
    if (!response.ok) throw new Error("prediction request failed");
    const data = await response.json();
    const partial = data.partial ?? "";
    suggestions = data.completions.length
      ? data.completions.map((item) => ({
          completion: completionSuffix(item.text, partial),
          next: item.next_words[0]?.token || "",
        }))
      : data.next_words.length
        ? [{ completion: "", next: data.next_words[0].token }]
        : [];
    index = 0;
    renderGhost();
  } catch (error) {
    if (error.name !== "AbortError") flash("Prediction unavailable");
  }
}

function cycle(step) {
  if (!suggestions.length) return;
  index = (index + step + suggestions.length) % suggestions.length;
  renderGhost();
}

function acceptSuggestion() {
  if (!suggestions.length) return;
  const { completion, next } = suggestions[index];
  stripGhost();
  insertAtCaret([completion, next].filter(Boolean).join(" ") + " ");
  schedulePrediction();
}

writer.addEventListener("input", schedulePrediction);

writer.addEventListener("paste", (event) => {
  event.preventDefault();
  insertAtCaret(event.clipboardData.getData("text/plain"));
  schedulePrediction();
});

document.addEventListener("keydown", (event) => {
  if (
    event.altKey &&
    !event.ctrlKey &&
    !event.shiftKey &&
    (event.key === "]" || event.code === "BracketRight")
  ) {
    event.preventDefault();
    cycle(1);
    return;
  }
  if (
    event.altKey &&
    !event.ctrlKey &&
    !event.shiftKey &&
    (event.key === "[" || event.code === "BracketLeft")
  ) {
    event.preventDefault();
    cycle(-1);
    return;
  }
  if (event.ctrlKey && event.key === "Enter") {
    event.preventDefault();
    insertAtCaret("\n");
    schedulePrediction();
    return;
  }
  if (event.key === "Enter") {
    event.preventDefault();
    if (suggestions.length) acceptSuggestion();
    return;
  }
  if (event.key === "Tab" && suggestions.length) {
    event.preventDefault();
    acceptSuggestion();
    return;
  }
  if (event.key === "Escape") {
    suggestions = [];
    index = 0;
    stripGhost();
    return;
  }
  if (event.ctrlKey && event.altKey && event.key === "ArrowUp") {
    event.preventDefault();
    temperature = Math.min(2, +(temperature + 0.1).toFixed(1));
    flash(`temperature ${temperature.toFixed(1)}`);
    schedulePrediction();
    return;
  }
  if (event.ctrlKey && event.altKey && event.key === "ArrowDown") {
    event.preventDefault();
    temperature = Math.max(0, +(temperature - 0.1).toFixed(1));
    flash(`temperature ${temperature.toFixed(1)}`);
    schedulePrediction();
  }
});

writer.focus();
