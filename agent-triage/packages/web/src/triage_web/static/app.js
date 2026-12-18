// The script of each page. Each page works without it; it adds:
//
// - `localTimes`: each `<time>` element in the time zone of the browser.
// - `autosave`: each field of a settings form saves by itself, with a check mark or the error.
// - `filter`: a filter box before each `[data-filter]` table or select.
// - `live`: each `[data-live]` region is fetched again every `LIVE_EVERY` ms.
//
// Text goes into the page only as text (`textContent`), never as HTML. The one exception is a
// `[data-live]` region, which comes from a fetch of the same page, parsed by `DOMParser`.

// The time a field waits after the last key before it saves.
const DELAY = 1500;
// The time between two fetches of a page with live regions.
const LIVE_EVERY = 30000;
// `YYYY-MM-DD HH:MM` and the zone abbreviation, in the time zone of the browser.
const TIME = new Intl.DateTimeFormat("en-US", {
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  hourCycle: "h23",
  timeZoneName: "short",
});

localTimes(document);
live();
autosave(document.querySelector("form.settings"));
document.querySelectorAll("[data-filter]").forEach(filter);

/** Shows each `<time datetime>` under `root` in the time zone of the browser. */
function localTimes(root) {
  for (const time of root.querySelectorAll("time[datetime]")) {
    const date = new Date(time.dateTime);
    if (Number.isNaN(date.getTime())) continue;
    const p = Object.fromEntries(TIME.formatToParts(date).map((x) => [x.type, x.value]));
    time.textContent = `${p.year}-${p.month}-${p.day} ${p.hour}:${p.minute} ${p.timeZoneName}`;
  }
}

/**
 * Adds a box before `target`, a table or a select, that hides each row or option whose text does
 * not hold the text of the box, and shows the count of the rows shown. `data-filter` names the rows.
 */
function filter(target) {
  const select = target.tagName === "SELECT";
  const items = select ? [...target.options] : [...target.tBodies[0].rows];
  const box = document.createElement("div");
  box.className = "filter";
  const input = document.createElement("input");
  input.type = "search";
  input.placeholder = `Filter ${target.dataset.filter}`;
  input.setAttribute("aria-label", input.placeholder);
  const count = document.createElement("span");
  count.className = "muted";
  count.setAttribute("aria-live", "polite");
  box.append(input, count);
  (target.closest(".scroll") || target).before(box);
  const update = () => {
    const text = input.value.trim().toLowerCase();
    let shown = 0;
    for (const item of items) {
      item.hidden = !item.textContent.toLowerCase().includes(text);
      if (!item.hidden) shown++;
    }
    if (select) {
      for (const group of target.querySelectorAll("optgroup")) {
        group.hidden = ![...group.children].some((option) => !option.hidden);
      }
    }
    count.textContent = `${shown} of ${items.length} shown`;
  };
  input.addEventListener("input", update);
  update();
}

/**
 * Fetches the page again every `LIVE_EVERY` ms while the tab is visible, and puts each
 * `[data-live]` region of the new page in place of the region of the same name. A mark after the
 * `<h1>` shows the time of the last update. An error, or a new page that lacks a region (for
 * example a PR page after the session ended), stops the updates and the mark says "not live".
 */
function live() {
  if (!document.querySelector("[data-live]")) return;
  const mark = document.createElement("span");
  mark.className = "live";
  document.querySelector("h1")?.append(" ", mark);
  const stamp = () => (mark.textContent = `updated ${new Date().toTimeString().slice(0, 8)}`);
  let timer = 0;
  let busy = false;
  let stopped = false;
  let last = Date.now();
  stamp();
  next();
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && Date.now() - last >= LIVE_EVERY) update();
  });

  // One timer at a time: each update sets the next one when it ends.
  function next() {
    clearTimeout(timer);
    if (!stopped) timer = setTimeout(update, LIVE_EVERY);
  }

  function stop(reason) {
    stopped = true;
    clearTimeout(timer);
    mark.classList.add("off");
    mark.textContent = "not live";
    mark.title = `Updates stopped: ${reason}. Load the page again.`;
  }

  async function update() {
    if (busy || stopped) return;
    busy = true;
    if (!document.hidden) await refresh();
    busy = false;
    next();
  }

  async function refresh() {
    last = Date.now();
    let page;
    try {
      const answer = await fetch(location.href, { cache: "no-store" });
      if (!answer.ok) return stop(`the server answered ${answer.status}`);
      // A parsed document is inert: it runs no script and loads nothing.
      page = new DOMParser().parseFromString(await answer.text(), "text/html");
    } catch {
      return stop("the server did not answer");
    }
    const pairs = [...document.querySelectorAll("[data-live]")].map((region) => [
      region,
      page.querySelector(`[data-live="${CSS.escape(region.dataset.live)}"]`),
    ]);
    if (pairs.some(([, fresh]) => !fresh)) return stop("the page changed");
    let changed = false;
    for (const [region, fresh] of pairs) {
      if (inUse(region)) continue;
      region.replaceWith(fresh);
      localTimes(fresh);
      changed = true;
    }
    if (changed) stamp();
  }
}

/** True if the user works in `region`: it has the focus, an open `<details>` or selected text. */
function inUse(region) {
  const selection = getSelection();
  return (
    region.contains(document.activeElement) ||
    region.querySelector("details[open]") !== null ||
    (!selection.isCollapsed && selection.containsNode(region, true))
  );
}

/** Makes each field of `form` save by itself. The Save button is hidden. */
function autosave(form) {
  if (!form) return;
  form.classList.add("autosave");
  // Enter on a checkbox must not post the whole form.
  form.addEventListener("submit", (event) => event.preventDefault());
  for (const field of form.querySelectorAll("[name]:not([type=hidden])")) {
    watch(form, field);
  }
}

/** The value of a field as the form sends it; a checkbox gives "1" or "0". */
function read(field) {
  return field.type === "checkbox" ? (field.checked ? "1" : "0") : field.value;
}

/** Saves `field` of `form` on Enter, on change, or `DELAY` ms after the last key. */
function watch(form, field) {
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
