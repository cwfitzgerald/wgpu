// The script of each page. Public pages show their content without it; the writes of maintainer
// pages need it.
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
labelColors(document);
const updateLive = live();
autosave(document.querySelector("form.settings"));
browserZone();
document.querySelector("select[name=theme]")?.addEventListener("change", showTheme);
dispatchButtons();
changeButtons();
closeBoxes();
document.querySelector("[data-logout]")?.addEventListener("click", logout);
document.querySelectorAll("[data-filter]").forEach(filter);
document.querySelectorAll("table[data-filter]").forEach(sortable);
addEventListener("keydown", slashKey);
copyButtons();
document.querySelectorAll("[data-find]").forEach(find);
sections();

/**
 * Sends a POST of `body`, an object of text values, with the CSRF token of the page. Gives the
 * answer, or throws if the server did not answer. The request continues if the user leaves the
 * page.
 */
function post(url, body = {}) {
  return fetch(url, {
    method: "POST",
    keepalive: true,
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

/**
 * Shows each `<time datetime>` under `root` in the time zone of the browser. A `time.ago` keeps
 * its text, such as "5 min ago", and gets the time as its title.
 */
function localTimes(root) {
  for (const time of root.querySelectorAll("time[datetime]")) {
    const date = new Date(time.dateTime);
    if (Number.isNaN(date.getTime())) continue;
    const p = Object.fromEntries(TIME.formatToParts(date).map((x) => [x.type, x.value]));
    const text = `${p.year}-${p.month}-${p.day} ${p.hour}:${p.minute} ${p.timeZoneName}`;
    if (time.classList.contains("ago")) time.title = text;
    else time.textContent = text;
  }
}

/**
 * Gives each `[data-color]` chip under `root` the color of its label, 6 hex digits, with dark or
 * light text by the lightness of the color, as GitHub does.
 */
function labelColors(root) {
  for (const chip of root.querySelectorAll("[data-color]")) {
    const hex = chip.dataset.color;
    if (!/^[0-9a-f]{6}$/.test(hex)) continue;
    const [r, g, b] = [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16));
    const light = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255 > 0.453;
    chip.style.setProperty("--label", `#${hex}`);
    chip.style.setProperty("--label-text", light ? "#1f2328" : "#ffffff");
  }
}

/**
 * Adds a box before the table `target` that hides each row whose text, with that of its `group`
 * row, does not hold each word of the box, and shows the count of the rows shown. `data-filter`
 * names the rows. If rows have a `data-state`, a select also hides each row of another state. A
 * `group` row shows while a row of its `<tbody>` shows. A table with no row shown gets one row that
 * says so, and keeps the widths of its columns.
 */
function filter(target) {
  const groups = [...target.querySelectorAll("tr.group")];
  const items = [...target.tBodies].flatMap((body) => [...body.rows]);
  for (const group of groups) items.splice(items.indexOf(group), 1);
  const box = document.createElement("div");
  box.className = "filter";
  const input = document.createElement("input");
  input.type = "search";
  input.placeholder = `Filter ${target.dataset.filter}`;
  input.setAttribute("aria-label", input.placeholder);
  const count = document.createElement("span");
  count.className = "muted";
  count.setAttribute("aria-live", "polite");
  box.append(input);
  const states = [...new Set(items.map((item) => item.dataset.state).filter(Boolean))];
  const state = document.createElement("select");
  state.setAttribute("aria-label", "State");
  for (const value of ["", ...states.sort()]) state.add(new Option(value || "All states", value));
  if (states.length) box.append(state);
  box.append(count);
  (target.closest(".scroll") || target).before(box);
  const heads = [...target.tHead.rows[0].cells];
  const none = target.tBodies[0].insertRow(0);
  none.setAttribute("role", "row");
  const cell = none.insertCell();
  cell.setAttribute("role", "cell");
  cell.className = "head muted";
  cell.colSpan = heads.length;
  none.hidden = true;
  const update = () => {
    const words = input.value.toLowerCase().split(/\s+/).filter(Boolean);
    const match = items.map((item) => {
      const group = item.parentNode.querySelector("tr.group")?.textContent ?? "";
      const text = `${group} ${item.textContent}`.toLowerCase();
      if (state.value && item.dataset.state !== state.value) return false;
      return words.every((word) => text.includes(word));
    });
    const shown = match.filter(Boolean).length;
    // Measure the columns before the rows go.
    if (shown > 0) {
      for (const th of heads) th.style.minWidth = "";
    } else if (none.hidden) {
      for (const th of heads) th.style.minWidth = `${th.offsetWidth}px`;
    }
    none.hidden = shown > 0;
    cell.textContent = "Nothing matches the filter.";
    items.forEach((item, i) => (item.hidden = !match[i]));
    for (const group of groups) {
      group.hidden = !items.some((item) => !item.hidden && item.parentNode === group.parentNode);
    }
    count.textContent = `${shown} of ${items.length} shown`;
  };
  input.addEventListener("input", update);
  state.addEventListener("change", update);
  update();
}

// Compares text with the numbers in it as numbers, case ignored.
const COLLATOR = new Intl.Collator("en", { numeric: true, sensitivity: "base" });

/**
 * Makes each header of `table` a button that sorts the rows of each `<tbody>` by the column,
 * ascending first, then descending. The key of a cell is its `data-sort`, else the `datetime` of its
 * `<time>`, else its text. Two keys that are numbers compare as numbers. A `group` row and the row
 * of `filter` stay first.
 */
function sortable(table) {
  const heads = [...table.tHead.rows[0].cells];
  const key = (cell) =>
    cell.dataset.sort ?? cell.querySelector("time")?.dateTime ?? cell.textContent.trim();
  const compare = (a, b) => {
    const x = a === "" ? NaN : Number(a);
    const y = b === "" ? NaN : Number(b);
    return Number.isNaN(x) || Number.isNaN(y) ? COLLATOR.compare(a, b) : x - y;
  };
  heads.forEach((head, i) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sort";
    button.append(...head.childNodes);
    head.append(button);
    button.addEventListener("click", () => {
      const up = head.getAttribute("aria-sort") !== "ascending";
      for (const h of heads) h.removeAttribute("aria-sort");
      head.setAttribute("aria-sort", up ? "ascending" : "descending");
      for (const body of table.tBodies) {
        const rows = [...body.rows].filter((row) => row.cells.length === heads.length);
        const keys = new Map(rows.map((row) => [row, key(row.cells[i])]));
        rows.sort((a, b) => compare(keys.get(a), keys.get(b)) * (up ? 1 : -1));
        body.append(...rows);
      }
    });
  });
}

/** Puts the focus in the first filter or find box on "/", if the focus is not in a field. */
function slashKey(event) {
  if (event.key !== "/" || event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.target.closest?.("input, select, textarea, [contenteditable]")) return;
  const box = document.querySelector(".filter input, .find input");
  if (!box) return;
  event.preventDefault();
  box.focus();
}

/**
 * Fetches the page again every `LIVE_EVERY` ms while the tab is visible, and puts each
 * `[data-live]` region of the new page in place of the region of the same name. `#updated` shows
 * the time of the load or of the last update. An error, or a new page that lacks a region (for
 * example a PR page after the session ended), stops the updates and the mark says "not live".
 * Gives a function that updates now, or nothing if `<main>` has no live region: the header alone
 * does not make a page live.
 */
function live() {
  const mark = document.getElementById("updated");
  if (!mark) return null;
  const stamp = () => (mark.textContent = `updated ${new Date().toTimeString().slice(0, 8)}`);
  stamp();
  if (!document.querySelector("main [data-live]")) return null;
  let timer = 0;
  let busy = false;
  let stopped = false;
  let last = Date.now();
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
      labelColors(fresh);
      changed = true;
    }
    if (changed) stamp();
  }
}

/** True if the user works in `region`: it has the focus, an open `<details>`, selected text, or a
    change that waits for its second click or its answer, or that failed. */
function inUse(region) {
  const selection = getSelection();
  return (
    region.contains(document.activeElement) ||
    region.querySelector(
      "details[open], button.confirm, [data-act]:disabled, .act-error:not(:empty)",
    ) !== null ||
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

/**
 * Shows the `[data-zone]` button if the time zone of the browser is an option of the `timezone`
 * select and is not selected. The button selects it, and `autosave` saves it.
 */
function browserZone() {
  const button = document.querySelector("[data-zone]");
  const select = document.querySelector("select[name=timezone]");
  if (!button || !select) return;
  const zone = Intl.DateTimeFormat().resolvedOptions().timeZone;
  if (![...select.options].some((option) => option.value === zone)) return;
  button.textContent = `Use ${zone}, the zone of this browser`;
  const update = () => (button.hidden = select.value === zone);
  button.addEventListener("click", () => {
    select.value = zone;
    select.dispatchEvent(new Event("change"));
  });
  select.addEventListener("change", update);
  update();
}

/** Shows the page in the theme of the select of `event`, as the server does on the next load. */
function showTheme(event) {
  const theme = event.target.value;
  document.querySelector("meta[name=color-scheme]").content =
    theme === "system" ? "light dark" : theme;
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
    // A saved setting can change a chart of the page.
    if (!error) updateLive?.();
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
 * Makes each `[data-dispatch]` button POST to its URL, also a button that a live region update
 * adds. The dialog of the page then shows the picks or the error. The live regions update.
 */
function dispatchButtons() {
  const dialog = document.querySelector("dialog.dispatch");
  // The padding is inside the dialog, so only a click on the backdrop is outside its box.
  dialog?.addEventListener("click", (event) => {
    const box = dialog.getBoundingClientRect();
    const inside =
      event.clientX >= box.left &&
      event.clientX <= box.right &&
      event.clientY >= box.top &&
      event.clientY <= box.bottom;
    if (event.target === dialog && !inside) dialog.close();
  });
  document.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-dispatch]");
    if (!button || button.disabled) return;
    button.disabled = true;
    try {
      const answer = await post(button.dataset.dispatch);
      if (answer.ok) {
        showDispatch(dialog, await answer.json());
      } else {
        const text =
          answer.status === 422 ? await errorText(answer) : "Load the page again.";
        showDialog(dialog, "No dispatch", text);
      }
    } catch {
      showDialog(dialog, "No dispatch", "The server did not answer.");
    }
    button.disabled = false;
    updateLive?.();
  });
}

/**
 * Makes each `[data-act]` button POST to its URL, with the reviewer of the `select` of its `.act`
 * box if it has one. A button with `data-confirm` first shows that text, and sends on a second
 * click within 3 s. The page then loads again, or the box shows the error. The listener is on the
 * document, so it also works for the buttons of a new live region.
 */
function changeButtons() {
  document.addEventListener("click", async (event) => {
    const button = event.target.closest?.("[data-act]");
    if (!button || button.disabled) return;
    if (button.dataset.confirm && !button.classList.contains("confirm")) {
      const text = button.textContent;
      button.style.minWidth = `${button.offsetWidth}px`;
      button.classList.add("confirm");
      button.textContent = button.dataset.confirm;
      setTimeout(() => {
        button.classList.remove("confirm");
        button.textContent = text;
        button.style.minWidth = "";
      }, 3000);
      return;
    }
    const box = button.closest(".act");
    const error = box.querySelector(".act-error");
    const select = box.querySelector("select");
    button.disabled = true;
    error.textContent = "";
    try {
      const answer = await post(button.dataset.act, select ? { reviewer: select.value } : {});
      if (answer.ok) return location.reload();
      error.textContent =
        answer.status === 422 ? await errorText(answer) : "Not changed. Load the page again.";
    } catch {
      error.textContent = "Not changed. The server did not answer.";
    }
    button.disabled = false;
  });
}

/** Closes each open "Reassign" box when a click or the focus goes outside it, and on Escape. */
function closeBoxes() {
  const close = (keep) => {
    for (const box of document.querySelectorAll("details.change[open]")) {
      if (box === keep) continue;
      // The focus must not be lost with the box.
      if (box.contains(document.activeElement)) box.querySelector("summary").focus();
      box.open = false;
    }
  };
  for (const type of ["click", "focusin"]) {
    document.addEventListener(type, (event) => close(event.target.closest("details.change")));
  }
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") close();
  });
}

/** A GitHub user with its avatar, as the `user` macro. */
function user(login) {
  const span = document.createElement("span");
  span.className = "login";
  const avatar = document.createElement("img");
  avatar.src = `https://avatars.githubusercontent.com/${encodeURIComponent(login)}?s=64`;
  avatar.alt = "";
  span.append(avatar, login);
  return span;
}

/** Opens `dialog` with the heading `title`, a close button and `content`. */
function showDialog(dialog, title, ...content) {
  const header = document.createElement("header");
  const heading = document.createElement("h2");
  heading.textContent = title;
  const close = document.createElement("button");
  close.type = "button";
  close.className = "btn small";
  close.textContent = "Close";
  close.addEventListener("click", () => dialog.close());
  header.append(heading, close);
  dialog.replaceChildren(header, ...content);
  dialog.showModal();
}

/**
 * Shows the dispatch `answer` in `dialog`: a box for each dispatch (of `answer.dispatches`, if it
 * has them) that has picks, with a line for each pick.
 */
function showDispatch(dialog, answer) {
  const dispatches = answer.dispatches ?? [answer];
  const boxes = document.createElement("div");
  boxes.className = "picks";
  let count = 0;
  for (const one of dispatches) {
    if (!one.picks.length) continue;
    count += one.picks.length;
    const box = document.createElement("section");
    const head = document.createElement("h3");
    const link = document.createElement("a");
    link.href = `/dispatches/${one.dispatch}`;
    link.append(one.reviewer ? user(one.reviewer) : `Dispatch ${one.dispatch}`);
    head.append(link);
    const list = document.createElement("ul");
    for (const pick of one.picks) {
      const line = document.createElement("li");
      const a = document.createElement("a");
      a.className = "pr-ref";
      a.href = `/pr/${pick.repo}/${pick.number}`;
      a.textContent = `${pick.repo}#${pick.number}`;
      const with_ = document.createElement("span");
      with_.className = "muted";
      if (pick.co_reviewer) with_.append(" with ", user(pick.co_reviewer));
      else if (pick.co_of) with_.append(" co-review for ", user(pick.reviewer));
      line.append(a, with_);
      list.append(line);
    }
    box.append(head, list);
    boxes.append(box);
  }
  const title = count ? `${count} ${count === 1 ? "pick" : "picks"}` : "No pick";
  showDialog(dialog, title, ...(count ? [boxes] : []));
}

/**
 * Makes each `[data-copy]` button copy the text of the element whose id it names. Without the
 * clipboard API (a page over http that is not on localhost), it selects the text instead.
 */
function copyButtons() {
  for (const button of document.querySelectorAll("[data-copy]")) {
    const name = button.textContent;
    button.addEventListener("click", async (event) => {
      // A button in a `<summary>` does not open or close its `<details>`.
      event.preventDefault();
      const target = document.getElementById(button.dataset.copy);
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.textContent);
        button.textContent = "Copied";
      } catch {
        target.closest("details")?.setAttribute("open", "");
        getSelection().selectAllChildren(target);
        button.textContent = "Selected";
      }
      setTimeout(() => (button.textContent = name), 1500);
    });
  }
}

/** Opens each closed `<details>` that holds `node`. */
function reveal(node) {
  for (let d = node.parentElement?.closest("details"); d; d = d.parentElement?.closest("details")) {
    d.open = true;
  }
}

/**
 * Adds a find box before `region`: it marks each match of its text in the region, case ignored,
 * with the CSS highlights `find` and `find-current`, shows the count, and goes to the next or the
 * previous match on Enter, Shift+Enter or the buttons. It also adds buttons that open or close
 * each `<details>` of the region.
 */
function find(region) {
  const bar = document.createElement("div");
  bar.className = "find";
  const input = document.createElement("input");
  input.type = "search";
  input.placeholder = `Find in ${region.dataset.find}`;
  input.setAttribute("aria-label", input.placeholder);
  const count = document.createElement("span");
  count.className = "muted";
  count.setAttribute("aria-live", "polite");
  const button = (text, action) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "btn small";
    b.textContent = text;
    b.addEventListener("click", action);
    return b;
  };
  const all = (open) => region.querySelectorAll("details").forEach((d) => (d.open = open));
  bar.append(
    input,
    button("↑", () => go(-1)),
    button("↓", () => go(1)),
    count,
    button("Open all", () => all(true)),
    button("Close all", () => all(false)),
  );
  region.before(bar);
  const marks = window.Highlight && CSS.highlights;
  let ranges = [];
  let at = -1;
  let timer = 0;
  // The text of the last search.
  let searched = "";

  function search() {
    searched = input.value;
    const text = searched.toLowerCase();
    ranges = [];
    at = -1;
    if (text) {
      // The text of the copy buttons is not part of the input.
      const skip = (node) =>
        node.parentElement.closest("button") ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT;
      const walker = document.createTreeWalker(region, NodeFilter.SHOW_TEXT, { acceptNode: skip });
      for (let node = walker.nextNode(); node; node = walker.nextNode()) {
        const value = node.data.toLowerCase();
        for (let i = value.indexOf(text); i >= 0; i = value.indexOf(text, i + text.length)) {
          const range = new Range();
          range.setStart(node, i);
          range.setEnd(node, i + text.length);
          ranges.push(range);
        }
      }
    }
    if (marks) {
      // One argument for each range can go past the limit of arguments of a call.
      const all = new Highlight();
      for (const range of ranges) all.add(range);
      marks.set("find", all);
    }
    show();
  }

  function go(step) {
    if (!ranges.length) return;
    at = (at + step + ranges.length) % ranges.length;
    const range = ranges[at];
    reveal(range.startContainer);
    // The text can be in a box that scrolls, such as a `<pre>`: scroll the box to the match.
    const box = range.startContainer.parentElement;
    box.scrollIntoView({ block: "center" });
    const match = range.getBoundingClientRect();
    const edge = box.getBoundingClientRect();
    box.scrollTop += match.top - edge.top - box.clientHeight / 2;
    box.scrollLeft += match.left - edge.left - box.clientWidth / 2;
    show();
  }

  function show() {
    if (marks) marks.set("find-current", new Highlight(...(at >= 0 ? [ranges[at]] : [])));
    if (!input.value) count.textContent = "";
    else if (!ranges.length) count.textContent = "no match";
    else count.textContent = `${at >= 0 ? at + 1 : "–"} of ${ranges.length}`;
  }

  input.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(search, 200);
  });
  input.addEventListener("keydown", (event) => {
    if (event.key !== "Enter") return;
    event.preventDefault();
    clearTimeout(timer);
    if (input.value !== searched) search();
    go(event.shiftKey ? -1 : 1);
  });
}

/**
 * Closes the table of contents of a run on a narrow screen, and opens the section of the URL
 * fragment when it changes.
 */
function sections() {
  const toc = document.querySelector("details.toc");
  if (!toc) return;
  if (matchMedia("(max-width: 900px)").matches) toc.open = false;
  const open = () => {
    const target = location.hash && document.getElementById(location.hash.slice(1));
    if (!target) return;
    if (target.tagName === "DETAILS") target.open = true;
    reveal(target);
    target.scrollIntoView();
  };
  addEventListener("hashchange", open);
  open();
}
