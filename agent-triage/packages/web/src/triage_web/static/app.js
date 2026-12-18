// Saves each field of a settings form by itself, and shows a check mark or the error next to it.
//
// A field saves when the user presses Enter, leaves it, or stops typing for `DELAY` ms. A checkbox
// or a select saves on change. The POST carries only that field and asks for a plain text answer.
// Server text goes into the page only through `textContent`.

const DELAY = 1500;
const form = document.querySelector("form.settings");

if (form) {
  form.classList.add("autosave");
  // Enter on a checkbox must not post the whole form.
  form.addEventListener("submit", (event) => event.preventDefault());
  for (const field of form.querySelectorAll("[name]:not([type=hidden])")) {
    watch(field);
  }
}

function read(field) {
  return field.type === "checkbox" ? (field.checked ? "1" : "0") : field.value;
}

function watch(field) {
  const row = field.closest(".field");
  const mark = document.createElement("span");
  mark.className = "mark";
  mark.setAttribute("role", "status");
  mark.title = "Saved";
  mark.setAttribute("aria-label", "Saved");
  field.parentElement.append(mark);
  // The last value sent. A value that the server refused waits for an edit; after a failure of
  // the network or the session, the same value can be sent again.
  let sent = read(field);
  let timer = 0;
  let busy = false;
  let again = false;

  async function save() {
    clearTimeout(timer);
    if (busy) {
      again = true;
      return;
    }
    const value = read(field);
    if (value === sent) return;
    busy = true;
    sent = value;
    const body = new URLSearchParams({ csrf: form.elements.csrf.value, [field.name]: value });
    let error = "";
    try {
      const answer = await fetch(form.action, {
        method: "POST",
        headers: { Accept: "text/plain" },
        body,
      });
      const plain = (answer.headers.get("content-type") || "").startsWith("text/plain");
      if (!answer.ok && plain) {
        error = await answer.text();
      } else if (!answer.ok) {
        error = "Not saved. Load the page again.";
        sent = null;
      }
    } catch {
      error = "Not saved. The server did not answer.";
      sent = null;
    }
    show(error);
    busy = false;
    if (again) {
      again = false;
      save();
    }
  }

  function show(error) {
    const id = `e-${field.name}`;
    let message = document.getElementById(id);
    row.classList.toggle("invalid", Boolean(error));
    mark.classList.remove("saved");
    if (error) {
      if (!message) {
        message = document.createElement("p");
        message.className = "field-error";
        message.id = id;
        row.append(message);
      }
      message.textContent = error;
      field.setAttribute("aria-invalid", "true");
      field.setAttribute("aria-describedby", id);
      mark.textContent = "";
      return;
    }
    message?.remove();
    field.removeAttribute("aria-invalid");
    field.removeAttribute("aria-describedby");
    mark.textContent = "✓";
    // Read the layout so that the animation starts again.
    void mark.offsetWidth;
    mark.classList.add("saved");
  }

  if (field.type === "checkbox" || field.tagName === "SELECT") {
    field.addEventListener("change", save);
    return;
  }
  field.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(save, DELAY);
  });
  field.addEventListener("change", save);
  field.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      save();
    }
  });
}
