// The script of each page. Public pages show their content without it; the writes of maintainer
// pages need it. It adds:
//
// - `localTimes`: each `<time>` element in the time zone of the browser.
// - `showPage`: the nav scrolls to the item of the page.
// - `autosave`: each field of a settings form saves by itself, with its state or the error.
// - `drawButtons`: each `[data-draw]` button runs a draw and shows its picks.
// - `filter`: a filter box before each `[data-filter]` table or select.
// - `live`: each `[data-live]` region is fetched again every `LIVE_EVERY` ms.
//
// Text goes into the page only as text (`textContent`), never as HTML. The one exception is a
// `[data-live]` region, which comes from a fetch of the same page, parsed by `DOMParser`.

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
showPage();
const updateLive = live();
autosave(document.querySelector("form.settings"));
drawButtons();
document.querySelector("[data-logout]")?.addEventListener("click", logout);
document.querySelectorAll("[data-filter]").forEach(filter);

/**
 * Sends a POST of `body`, an object of text values, with the CSRF token of the page. Gives the
 * answer, or throws if the server did not answer.
 */
function post(url, body = {}) {
  return fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-CSRF-Token": document.querySelector("meta[name=csrf]")?.content ?? "",
    },
    body: JSON.stringify(body),
  });
}

/** The error text of a 422 answer: the message of each field, one on each line. */
async function errorText(answer) {
  return Object.values((await answer.json()).errors).join("\n");
}

async function logout() {
  try {
    await post("/logout");
  } finally {
    location.assign("/");
  }
}

/** Shows each `<time datetime>` under `root` in the time zone of the browser. */
function localTimes(root) {
  for (const time of root.querySelectorAll("time[datetime]")) {
    const date = new Date(time.dateTime);
    if (Number.isNaN(date.getTime())) continue;
    const p = Object.fromEntries(TIME.formatToParts(date).map((x) => [x.type, x.value]));
    time.textContent = `${p.year}-${p.month}-${p.day} ${p.hour}:${p.minute} ${p.timeZoneName}`;
  }
}

/** Scrolls the nav, a row that scrolls on a phone, so that the item of the page is in the middle. */
function showPage() {
  const nav = document.querySelector("nav");
  const item = nav?.querySelector("[aria-current]");
  if (!item) return;
  const left = item.getBoundingClientRect().left - nav.getBoundingClientRect().left;
  nav.scrollLeft += left - (nav.clientWidth - item.offsetWidth) / 2;
}

/**
 * Adds a box before `target`, a table or a select, that hides each row or option whose text does
 * not hold the text of the box, and shows the count of the rows shown. `data-filter` names the rows.
 * A table with no row shown gets one row that says so, and keeps the widths of its columns. A select
 * selects its first option shown. When the focus leaves the box, but not for the select, the select
 * gets a `change` event, so that a form with `autosave` saves the option shown.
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
  let none = null;
  const heads = select ? [] : [...target.tHead.rows[0].cells];
  if (!select) {
    none = target.tBodies[0].insertRow(0);
    none.setAttribute("role", "row");
    const cell = none.insertCell();
    cell.setAttribute("role", "cell");
    cell.className = "head muted";
    cell.colSpan = heads.length;
    none.hidden = true;
  }
  const update = () => {
    const text = input.value.trim().toLowerCase();
    const match = items.map((item) => item.textContent.toLowerCase().includes(text));
    const shown = match.filter(Boolean).length;
    if (none) {
      // Measure the columns before the rows go.
      if (shown > 0) {
        for (const th of heads) th.style.minWidth = "";
      } else if (none.hidden) {
        for (const th of heads) th.style.minWidth = `${th.offsetWidth}px`;
      }
      none.hidden = shown > 0;
      none.cells[0].textContent = `Nothing matches "${input.value.trim()}".`;
    }
    items.forEach((item, i) => (item.hidden = !match[i]));
    if (select) {
      for (const group of target.querySelectorAll("optgroup")) {
        group.hidden = ![...group.children].some((option) => !option.hidden);
      }
      const first = items.find((option) => !option.hidden);
      if (first && target.selectedOptions[0]?.hidden) target.value = first.value;
    }
    count.textContent = `${shown} of ${items.length} shown`;
  };
  input.addEventListener("input", update);
  if (select) {
    input.addEventListener("blur", (event) => {
      if (event.relatedTarget !== target) target.dispatchEvent(new Event("change"));
    });
  }
  update();
}

/**
 * Fetches the page again every `LIVE_EVERY` ms while the tab is visible, and puts each
 * `[data-live]` region of the new page in place of the region of the same name. A line after the
 * `<h1>` shows the time of the last update. An error, or a new page that lacks a region (for
 * example a PR page after the session ended), stops the updates and the mark says "not live".
 * Gives a function that updates now, or nothing if the page has no live region.
 */
function live() {
  if (!document.querySelector("[data-live]")) return null;
  const mark = document.createElement("p");
  mark.className = "live";
  document.querySelector("h1")?.after(mark);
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
  return update;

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

/** Makes each field of `form` save by itself. */
function autosave(form) {
  if (!form) return;
  // Enter on a checkbox must not submit the form.
  form.addEventListener("submit", (event) => event.preventDefault());
  for (const field of form.querySelectorAll("[name]")) watch(form, field);
}

/** The value of a field as the server takes it; a checkbox gives "1" or "0". */
function read(field) {
  return field.type === "checkbox" ? (field.checked ? "1" : "0") : field.value;
}

/** Saves `field` of `form` on change (for a text field, when the focus leaves it) and on Enter. */
function watch(form, field) {
  const row = field.closest(".field");
  // The state of the last save: "Saving…", then "Saved", which fades; empty after an error.
  const mark = document.createElement("span");
  mark.className = "mark";
  mark.setAttribute("role", "status");
  field.parentElement.append(mark);
  // The last value sent. A value that the server refused waits for an edit; after a failure of
  // the network or the session, the same value can be sent again.
  let sent = read(field);
  let busy = false;
  let again = false;

  async function save() {
    if (busy) {
      again = true;
      return;
    }
    const value = read(field);
    if (value === sent) return;
    busy = true;
    sent = value;
    mark.classList.remove("saved");
    mark.textContent = "Saving…";
    let error = "";
    try {
      const answer = await post(form.action, { [field.name]: value });
      if (answer.status === 422) {
        error = await errorText(answer);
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
      message.setAttribute("role", "alert");
      message.textContent = error;
      field.setAttribute("aria-invalid", "true");
      field.setAttribute("aria-describedby", id);
      mark.textContent = "";
      return;
    }
    message?.remove();
    field.removeAttribute("aria-invalid");
    field.removeAttribute("aria-describedby");
    mark.textContent = "Saved";
    // Read the layout so that the animation starts again.
    void mark.offsetWidth;
    mark.classList.add("saved");
  }

  field.addEventListener("change", save);
  field.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && field.tagName === "INPUT") {
      event.preventDefault();
      save();
    }
  });
}

/**
 * Makes each `[data-draw]` button POST to its URL. The `.draw-result` box then shows the picks,
 * each with a link to its PR, and a link to the draw page, or the error. The live regions update.
 */
function drawButtons() {
  const result = document.querySelector(".draw-result");
  for (const button of document.querySelectorAll("[data-draw]")) {
    button.addEventListener("click", async () => {
      button.disabled = true;
      result.className = "draw-result";
      result.textContent = "Drawing…";
      try {
        const answer = await post(button.dataset.draw);
        if (answer.ok) {
          showDraw(result, await answer.json());
        } else {
          result.className = "draw-result error";
          result.textContent =
            answer.status === 422 ? await errorText(answer) : "No draw. Load the page again.";
        }
      } catch {
        result.className = "draw-result error";
        result.textContent = "No draw. The server did not answer.";
      }
      button.disabled = false;
      updateLive?.();
    });
  }
}

/** Shows the draw `answer` in `box`: a line for the draw, then a line for each pick. */
function showDraw(box, answer) {
  box.className = "draw-result notice";
  const head = document.createElement("p");
  const link = document.createElement("a");
  link.href = `/draws/${answer.draw}`;
  link.textContent = `Draw ${answer.draw}`;
  const n = answer.picks.length;
  head.append(link, n ? `: ${n} ${n === 1 ? "pick" : "picks"}.` : ": no pick.");
  box.replaceChildren(head);
  for (const pick of answer.picks) {
    const line = document.createElement("p");
    const a = document.createElement("a");
    a.href = `/pr/${pick.repo}/${pick.number}`;
    a.textContent = `${pick.repo}#${pick.number}`;
    line.append(a);
    if (pick.co_reviewer) line.append(`, co-reviewer ${pick.co_reviewer}`);
    box.append(line);
  }
}
