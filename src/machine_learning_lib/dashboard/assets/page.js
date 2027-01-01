"use strict";

const DATA = JSON.parse(document.getElementById("data").textContent);
const LIMIT = 6; // One color per run. The palette has six that stay distinct.
const BOARDS = DATA.boards;
const RUNS = new Map();
const picked = new Set();
BOARDS.forEach((board) => {
  const twins = BOARDS.filter((b) => b.name === board.name && b.version === board.version);
  board.id = [twins.length > 1 || !board.name ? board.project : null, board.name, board.version, board.name ? null : board.problem]
    .filter((part) => part !== null).join("~");
  board.title = board.name || board.project;
  // The place counts 1, 2, 3. Runs with equal scores share a rank but not a place.
  board.runs.forEach((run, i) => RUNS.set(run.id, { ...run, board, place: run.rank === null ? null : i + 1 }));
  board.runs = board.runs.map((run) => RUNS.get(run.id));
});

/* Text from the runs only ever reaches the page as text nodes. */
function h(tag, props, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "style") for (const [k, v] of Object.entries(value)) node.style.setProperty(k, v);
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.flat(3).filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}
function s(tag, props) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(props || {})) node.setAttribute(key, value);
  return node;
}

/* Values */
const finite = (v) => typeof v === "number" && Number.isFinite(v);
function fmt(v) {
  if (!finite(v)) return "not saved";
  if (v !== 0 && Math.abs(v) < 1e-4) return v.toExponential(2);
  if (Math.abs(v) >= 1e6) return large(v, 4);
  const digits = v === 0 ? 0 : Math.max(0, 3 - Math.floor(Math.log10(Math.abs(v))));
  return v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}
/* 5,730,000 is 5.73M. Above a thousand trillions only an exponent is short. */
const large = (v, digits) => (Math.abs(v) >= 1e15 ? v.toExponential(2) : v.toLocaleString("en-US", { notation: "compact", minimumSignificantDigits: digits, maximumSignificantDigits: digits }));
const signed = (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + fmt(Math.abs(v));
const plural = (n, word) => `${n.toLocaleString("en-US")} ${n === 1 ? word : `${word.replace(/([^aeiou])y$/, "$1ie")}s`}`;
function when(text) {
  const date = new Date(text);
  if (isNaN(date)) return "";
  const day = { day: "numeric", month: "short" }, hour = { hour: "2-digit", minute: "2-digit" };
  return date.getFullYear() === new Date(DATA.read_at).getFullYear() ? date.toLocaleString("en-GB", { ...day, ...hour }) : date.toLocaleDateString("en-GB", { ...day, year: "numeric" });
}
const took = (sec) => !finite(sec) ? null : sec < 90 ? `${sec.toFixed(sec < 10 ? 1 : 0)} s` : sec < 5400 ? `${(sec / 60).toFixed(1)} min` : `${(sec / 3600).toFixed(1)} h`;
const words = (name) => name.replaceAll("_", " ");
const first = (text) => text[0].toUpperCase() + text.slice(1);
const NAMES = {
  mae: "MAE", mse: "MSE", rmse: "RMSE", mape: "MAPE", r2: "R²", roc_auc: "ROC AUC", auc_pr: "PR AUC",
  binary_log_loss: "Log loss", macro_f1: "Macro F1", recall_at_1pct_fpr: "Recall at 1% FPR",
};
/* A project can have metrics of its own, such as ndcg_at_10. Known short forms stay in capitals. */
const SHORT = /\b(auc|bleu|f1|fpr|iou|ks|mae|map|mape|mase|mrr|mse|ndcg|pr|rmse|rmsle|roc|smape|tpr|wape)\b/g;
const metricName = (name) => NAMES[name] || first(words(name).replace(SHORT, (part) => part.toUpperCase()));
/* Inside a sentence, "Log loss" is lowercase and "MAE" is not. */
const inline = (name) => metricName(name).replace(/^[A-Z](?=[a-z])/, (letter) => letter.toLowerCase());
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const color = (i) => `var(--s${i + 1})`;

const REASONS = {
  opted_out: "Kept off the leaderboard when it was started",
  abandoned: "Its experiment was discarded",
  over_budget: "Took longer than the leaderboard allows",
  diagnostic: "A diagnostic, not a competing model",
  incompatible: "Breaks a rule of this leaderboard, so its score is not comparable",
  incomplete: "Its scores are incomplete",
  unverified: "Its test rows could not be verified",
  disputed: "Its W&B copy does not match what was saved",
  failed: "The run failed",
  running: "Running, or W&B does not show its scores yet",
  no_leaderboard: "Not part of a leaderboard",
};
const reason = (run) => REASONS[run.reason] || words(run.reason || "");
function fitted(run) {
  const { headline, task } = run.record;
  if (headline && headline.aggregation === "mean") return `Mean of ${headline.fits} folds`;
  if (task === "train") return "One fit";
  return words(task)[0].toUpperCase() + words(task).slice(1);
}
const PROBLEMS = { binary: "Binary classification", multiclass: "Multiclass classification", regression: "Regression" };
const problemName = (board) => (board.problem ? PROBLEMS[board.problem] || first(words(board.problem)) : null);
const score = (run) => (run.record.headline ? run.record.headline.value : null);
const url = (board, ...rest) => "#" + [board.id, ...rest].map(encodeURIComponent).join("/");
const compareUrl = (board, ids) => url(board, "compare", ids.join(","));

/* Better or worse, for a metric whose direction is known. */
function verdict(board, metric, delta) {
  const way = board.directions[metric];
  if (!way || delta === 0) return null;
  return (way === "min") === delta < 0 ? "better" : "worse";
}
const comparable = (a, b) => {
  const key = (r) => r.state === "verified" && r.record.fingerprints && r.record.fingerprints.scoring;
  return Boolean(key(a)) && key(a) === key(b);
};

/* Scales */
function ticks(low, high, count) {
  const raw = (high - low) / count || 1;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((v) => v >= raw * 0.999);
  const result = [];
  for (let i = Math.ceil(low / step - 1e-9); i * step <= high + step * 1e-9; i++) result.push(+(i * step).toPrecision(12));
  return result;
}
const tickText = (v) => v.toLocaleString("en-US", { maximumFractionDigits: 6 });
function scoreScale(runs, metric) {
  const values = runs.flatMap((run) => [run.record.metrics["test/" + metric], ...folds(run, metric)]).filter(finite);
  const low = Math.min(...values), high = Math.max(...values);
  const pad = (high - low || Math.abs(high) || 1) * 0.08;
  const from = low - pad, to = high + pad;
  return { at: (v) => `${((v - from) / (to - from)) * 100}%`, ticks: ticks(from, to, 5) };
}
/* A search fits every value on every fold. Only the chosen value is scored on the test rows. */
const chosenFolds = (run) => run.folds.filter((row) => !run.record.selected_point || row.point_id === run.record.selected_point);
const folds = (run, metric) => chosenFolds(run)
  .map((row) => row["test/" + metric]).filter(finite);

/* Tooltip, on hover and on keyboard focus */
const tip = document.querySelector(".tip");
function showTip(x, y, title, rows) {
  tip.replaceChildren(h("span", {}, title), ...rows.map(([value, label, c]) =>
    h("div", c ? { style: { "--c": c } } : { style: { "--c": "transparent" } }, h("b", { class: "num" }, value), h("span", {}, label))));
  tip.hidden = false;
  const box = tip.getBoundingClientRect();
  tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - box.width - 8)) + "px";
  tip.style.top = (y + 18 + box.height > innerHeight ? y - box.height - 12 : y + 18) + "px";
}
const hideTip = () => { tip.hidden = true; };
function withTip(node, title, rows) {
  node.tabIndex = 0;
  node.setAttribute("aria-label", `${title}: ${rows.map(([v, l]) => `${l} ${v}`).join(", ")}`);
  node.addEventListener("pointermove", (e) => showTip(e.clientX, e.clientY, title, rows));
  node.addEventListener("focus", () => { const b = node.getBoundingClientRect(); showTip(b.left + b.width / 2, b.bottom - 8, title, rows); });
  node.addEventListener("pointerleave", hideTip);
  node.addEventListener("blur", hideTip);
  return node;
}

/* A run on the shared score axis: hollow dots are folds, the solid dot is its score. */
function strip(run, metric, scale, best, c) {
  const value = run.record.metrics["test/" + metric];
  const parts = folds(run, metric);
  const mark = (cls, v) => h("i", { class: cls, style: { left: scale.at(v), ...(c ? { "--c": c } : {}) } });
  const node = h("div", { class: "strip" }, h("i", { class: "rail" }));
  if (finite(best)) {
    node.append(h("i", { class: "best", style: { left: scale.at(best) } }));
    if (finite(value) && value !== best) {
      const [a, b] = [Math.min(value, best), Math.max(value, best)];
      node.append(h("i", { class: "diff", style: { left: scale.at(a), width: `calc(${scale.at(b)} - ${scale.at(a)})` } }));
    }
  }
  parts.forEach((v) => node.append(mark("fold", v)));
  if (finite(value)) node.append(mark("dot", value));
  const rows = [[fmt(value), parts.length ? "mean" : "score", c], ...parts.map((v, i) => [fmt(v), `fold ${i + 1}`])];
  return withTip(node, run.label, rows);
}
/* A narrow axis shows every second number. */
const axisTicks = (scale, narrow) => h("div", { class: "ticks num" }, scale.ticks.filter((_, i) => !narrow || scale.ticks.length < 4 || i % 2 === 0).map((t) => h("span", { style: { left: scale.at(t) } }, tickText(t))));

/* Settings */
const settingKey = (row) => `${row.group}/${row.name}`;
const settings = (run) => new Map(run.settings.map((row) => [settingKey(row), row]));
function differing(runs) {
  const maps = runs.map(settings);
  const keys = [...new Set(maps.flatMap((m) => [...m.keys()]))];
  return keys.filter((key) => {
    const rows = maps.map((m) => m.get(key));
    return rows.some((r) => r && r.used) && rows.some((r) => !same(r && r.value, rows[0] && rows[0].value));
  });
}
function valueText(value) {
  if (value === undefined) return "not set";
  if (Array.isArray(value)) return value.length > 3 ? plural(value.length, "column") : value.map(valueText).join(", ");
  if (typeof value === "object" && value !== null) return JSON.stringify(value);
  return typeof value === "boolean" ? (value ? "yes" : "no") : String(value);
}
function listChange(value, base) {
  if (!Array.isArray(value) || !Array.isArray(base)) return null;
  const plus = value.filter((v) => !base.includes(v)), minus = base.filter((v) => !value.includes(v));
  return [plus.length ? `Added: ${plus.join(", ")}` : null, minus.length ? `Removed: ${minus.join(", ")}` : null].filter(Boolean);
}

/* Notes that belong next to any score */
function cautions(board, runs) {
  const notes = [];
  if (board.test_rows && board.test_rows < 1000) {
    notes.push(`Scores come from ${plural(board.test_rows, "test row")}. A small gap between two runs can be chance.`);
  } else if (!board.test_rows && board.metric && runs.length > 1) {
    notes.push("The number of test rows is only saved by cross-validation, and this leaderboard has none yet. Treat small gaps with care.");
  }
  const kinds = new Set(runs.filter((r) => r.record.headline).map((r) => r.record.headline.aggregation));
  if (kinds.size > 1) notes.push("A cross-validation score is a mean of models that each trained on only part of the rows. Expect it to look a little worse than one fit on all of them.");
  return notes.length ? h("p", { class: "note" }, notes.join(" ")) : null;
}

/* The rules that help to read a ranking. They come from the leaderboard file. */
const rulesOf = (board) => board.rules || {};
const between = ({ min = null, max = null }) => (max === null ? `at least ${fmt(min)}` : min === null ? `at most ${fmt(max)}` : `from ${fmt(min)} to ${fmt(max)}`);
const segmentGates = (board) => (board.segments ? board.segments.gates : []);
const hasChecks = (board) => Boolean(rulesOf(board).checks || segmentGates(board).length);
function checked(run) {
  const { failed_checks: checks, failed_segment_gates: gates } = run;
  if (!checks && !gates) return "–";
  const failed = [...(checks || []).map((name) => `${metricName(name)} ${fmt(of(run, name))}`),
    ...(gates || []).map(({ metric, segment, value }) => `${metricName(metric)} in ${words(segment)} ${finite(value) ? fmt(value) : "undefined"}`)];
  // Without scores by segment, a file with gates on segments only has checked nothing yet.
  return [failed.length ? "Fails" : checks || run.segments ? "Passes" : "–", failed.map((text) => h("div", { class: "sub small" }, text)),
    !run.segments && segmentGates(run.board).length ? h("div", { class: "sub small" }, "Not scored by segment yet") : null];
}
function reading(board) {
  const { checks, tie_within: tie, notes } = rulesOf(board), gates = segmentGates(board);
  if (!board.rules && !gates.length) return null;
  return h("section", {}, h("h2", {}, "How to read it"),
    checks ? h("p", { class: "note" }, `A run passes the checks with ${Object.entries(checks).map(([name, range]) => `${inline(name)} ${between(range)}`).join(", and ")}. The checks do not change its place.`) : null,
    gates.length ? h("p", { class: "note" }, `In a segment, a run passes with ${gates.map((gate) => `${inline(gate.metric)} in ${words(gate.segment)} ${between(gate)}`).join(", and ")}.`) : null,
    tie ? h("p", { class: "note" }, `Runs within ${percent(tie)} of the best one${hasChecks(board) ? " that passes" : ""} are tied for first.`) : null,
    notes ? notes.split(/\n+/).map((line) => h("p", { class: "note" }, line)) : null);
}

/* Metrics of a board, with the one that decides the ranking first */
const of = (run, metric, split = "test") => run.record.metrics[`${split}/${metric}`];
const wayOf = (board, metric) => board.directions[metric];
const isFolds = (run) => run.record.headline && run.record.headline.aggregation === "mean";
function bestOf(board, runs, metric, split) {
  const values = runs.map((run) => of(run, metric, split)).filter(finite);
  if (!values.length || !wayOf(board, metric)) return null;
  return wayOf(board, metric) === "min" ? Math.min(...values) : Math.max(...values);
}
/* Two computers can round the same score differently in its last digits. */
const near = (a, b) => a === b || Math.abs(a - b) <= 1e-9 * Math.max(Math.abs(a), Math.abs(b));
/* The change from one score to another, as a share of the first. */
function change(board, metric, value, base) {
  if (!finite(value) || !finite(base)) return null;
  if (near(value, base)) return { word: null, share: 0, delta: 0, text: "same" };
  const word = verdict(board, metric, value - base);
  const share = base === 0 ? null : Math.abs((value - base) / base);
  // A share says little when one score is negative, as R² can be.
  return { word, share, delta: value - base, text: share === null || value * base <= 0 ? signed(value - base) : `${percent(share)} ${word || (value > base ? "higher" : "lower")}` };
}
const percent = (share) => share < 0.0005 ? "<0.1%" : `${(share * 100).toFixed(share < 0.0995 ? 1 : 0)}%`;
/* What a run changed, against the run it is compared with */
function recipe(run) {
  const model = run.settings.filter((row) => row.group === "Model");
  const name = model.find((row) => row.name === "estimator");
  const numbers = model.filter((row) => typeof row.value === "number").slice(0, 4).map((row) => `${words(row.name)} ${row.value}`);
  return [name ? first(words(name.value)) : null, ...numbers].filter(Boolean).join(", ");
}
function changes(run, base) {
  const from = settings(base), to = settings(run);
  return differing([base, run]).filter((key) => !key.startsWith("Task/")).map((key) => {
    const row = to.get(key) || from.get(key), a = (from.get(key) || {}).value, b = (to.get(key) || {}).value;
    return { name: words(row.name), from: valueText(a), to: valueText(b) };
  });
}
function pills(run, base, most = 3) {
  const list = changes(run, base);
  return list.length ? h("span", { class: "pills" }, list.slice(0, most).map((c) => h("span", { class: "chip" }, `${c.name} ${c.to}`, h("span", {}, ` was ${c.from}`))),
    list.length > most ? h("span", { class: "chip" }, `and ${list.length - most} more`) : null) : null;
}

/* A model is one leaderboard with every version of its rules. Runs without a leaderboard are kept together. */
const others = (board) => BOARDS.filter((b) => b !== board && board.name && b.name === board.name && b.project === board.project);
const isCurrent = (board) => Boolean(board.name) && !others(board).some((b) => b.version > board.version);
const loose = BOARDS.filter((board) => !board.name);
/* Two projects can use the same name for a leaderboard. */
const shared = (board) => BOARDS.some((b) => b.name === board.name && b.project !== board.project);
const MODELS = BOARDS.filter(isCurrent).map((board) => ({ name: shared(board) ? `${board.name}, ${board.project}` : board.name, kind: board.problem, boards: [board, ...others(board)] }));
if (loose.length) MODELS.push({ name: "Not ranked", kind: null, boards: loose });
const modelOf = (board) => MODELS.find((model) => model.boards.includes(board));
const old = (board) => (board.name && !isCurrent(board) ? `rules version ${board.version}` : null);
/* Experiments are numbered in the order they started, across the versions of a model. */
const byStart = (a, b) => (a.trial.started_at < b.trial.started_at ? -1 : 1);
const studies = (model) => model.boards.flatMap((board) => board.experiments.map((trial) => ({ board, trial }))).sort(byStart)
  .map(({ board, trial }, i) => ({ board, trial: { ...trial, number: i + 1 }, runs: trial.run_ids.map((id) => RUNS.get(id)) }));
const chapters = (board) => studies(modelOf(board)).filter((study) => study.board === board).map((study) => study.trial);
const chapterOf = (board, run) => chapters(board).find((trial) => trial.run_ids.includes(run.id));
const trialUrl = (board, trial) => url(board, "experiment", String(trial.number));
const trialLink = (board, trial, text) => h("a", { href: trialUrl(board, trial) }, text);
/* A whole row opens its run. The name stays a real link for the keyboard and for new tabs. */
const opens = (href) => (e) => {
  if (e.target.closest("a, input, button") || String(getSelection())) return;
  if (e.metaKey || e.ctrlKey) open(href); else location.hash = href;
};
const question = (trial) => trial.hypotheses[0] || trial.label || "No question was saved";
/* The run that a result is measured against: the finding names one, or else the reference config. */
function against(board, run) {
  const named = run.findings.map((item) => RUNS.get(item.baseline_run_id)).find((other) => other && other.board === board && other !== run);
  const base = named || RUNS.get(board.baseline_run_id);
  return base && base !== run ? base : null;
}

/* The three pages share one row of tabs, with a tab for each model */
function tabs(current, view) {
  const items = view === "logbook" ? [null, ...MODELS] : MODELS;
  const about = (model) => {
    if (!model) return "Together";
    const runs = model.boards.reduce((sum, board) => sum + board.runs.length, 0);
    return [model.kind ? first(words(model.kind)) : null, view === "" ? plural(runs, "run") : view === "logbook" ? null : plural(studies(model).length, "experiment")].filter(Boolean).join(", ") || "No leaderboard";
  };
  return h("nav", { class: "tabs", "aria-label": "Models" }, items.map((model) =>
    h("a", { href: model ? url(model.boards[0], ...(view ? [view] : [])) : "#/logbook", "aria-current": model === current ? "page" : null },
      h("b", {}, model ? model.name : "All models"), h("span", {}, about(model)))));
}

/* Leaderboard: the table first, then a chart for each metric */
function boardView(board) {
  const model = modelOf(board);
  document.title = `${board.name || model.name}, leaderboard`;
  if (!board.name) return [
    tabs(model, ""), h("h1", {}, "Not ranked"),
    h("p", { class: "facts-line" }, "Runs that belong to no leaderboard, such as pilots and checks of a saved model. Each kind of model has its own table."),
    model.boards.map((b) => h("section", { class: "model" }, h("h2", {}, [b.project, (problemName(b) || "").toLowerCase()].filter(Boolean).join(", ")), rankingTable(b, []))),
  ];
  const ranked = board.runs.filter((run) => run.rank !== null);
  const way = board.metric && wayOf(board, board.metric);
  const facts = [problemName(board), board.metric ? `ranked by ${inline(board.metric)}${way ? `, ${way === "min" ? "lower" : "higher"} is better` : ""}` : null].filter(Boolean).join(", ");
  return [
    tabs(model, ""), h("h1", {}, model.name),
    h("p", { class: "facts-line" }, facts, others(board).length ? [`. Rules version ${board.version}. `, others(board).map((b, i) => [i ? ", " : "", h("a", { href: url(b) }, `See version ${b.version}`), ` (${plural(b.runs.length, "run")})`])] : "."),
    rankingTable(board, ranked),
    cautions(board, ranked),
    reading(board),
    board.segments ? segmentTable(board) : null,
    ranked.length ? metricCharts(board, ranked) : null,
  ];
}

/* The first two sentences: the result, and usually the decision. A decimal point does not end one. */
const opening = (text) => (text || "No conclusion was written.").split(/(?<=[.!?])\s+(?=\p{Lu})/u).slice(0, 2).join(" ");

/* A row of choices where one is on */
function choices(label, options, current, pick) {
  return h("div", { class: "choices", role: "group", "aria-label": label }, options.map(([value, text]) =>
    h("button", { type: "button", "aria-pressed": String(value === current), onclick: () => pick(value) }, text)));
}

let charting = "rank";
function metricCharts(board, ranked) {
  const holder = h("section", {});
  const draw = () => {
    const over = charting === "time" && ranked.length > 1;
    holder.replaceChildren(
      h("div", { class: "heading" }, h("h2", {}, "Metrics"), ranked.length > 1 ? choices("Order of the runs", [["rank", "By rank"], ["time", "Over time"]], over ? "time" : "rank", (value) => { charting = value; draw(); }) : null),
      h("div", { class: "charts" }, orderedMetrics(board, ranked).map((metric) => (over ? movement : bars)(board, ranked, metric))),
      h("p", { class: "sub small under" }, over ? "Runs from oldest to newest. The line is the best score so far." : ranked.length > 1 ? "The filled bar has the best score." : "",
        ranked.some((run) => chosenFolds(run).length > 1) ? " The thin line on a cross-validation run spans its folds." : "", !over && ranked.length > MOST ? ` The first ${MOST} runs are shown.` : ""));
  };
  draw();
  return holder;
}
const MOST = 6;
/* Long names often differ only at the end, so the middle is cut. */
const short = (name) => (name.length > 16 ? `${name.slice(0, 6)}…${name.slice(-9)}` : name);
const compact = (v) => (Math.abs(v) >= 1e6 ? large(v, 3) : Math.abs(v) >= 1000 ? Math.round(v).toLocaleString("en-US") : v.toLocaleString("en-US", { maximumSignificantDigits: 3, minimumSignificantDigits: 3 }));
const subtitle = (board, metric, way = wayOf(board, metric)) =>
  `${metric === board.metric ? "Decides the ranking. " : ""}${way ? `${way === "min" ? "Lower" : "Higher"} is better` : "Neither side is marked as better"}`;
/* Bars start at zero, so their lengths compare honestly. */
function bars(board, ranked, metric) {
  const runs = ranked.slice(0, MOST).filter((run) => finite(of(run, metric))), best = bestOf(board, ranked, metric);
  return h("figure", {}, h("h3", {}, metricName(metric)), h("p", { class: "sub small" }, subtitle(board, metric)), responsive((width) => {
    const values = runs.flatMap((run) => [of(run, metric), ...folds(run, metric)]);
    const low = Math.min(0, ...values), high = Math.max(0, ...values), span = high - low || 1;
    const longest = Math.max(...runs.flatMap((run) => pieces(run.label)).map((piece) => piece.trim().length));
    const tilt = width / runs.length < Math.max(64, longest * 6.6), inset = tilt ? 40 : 0;
    const step = Math.min((width - inset) / runs.length, 132), size = Math.min(step - 12, 72);
    const names = runs.map((run) => wrap(run.label, Math.max(longest, Math.floor(step / 6.6))));
    const up = 26, floor = 190, height = floor + (tilt ? 92 : 12 + 16 * Math.max(2, ...names.map((lines) => lines.length)));
    const Y = (v) => floor - ((v - low) / span) * (floor - up), X = (i) => inset + step * i + step / 2;
    const svg = s("svg", { viewBox: `0 0 ${width} ${height}`, height, role: "group", "aria-label": `${metricName(metric)} of ${plural(runs.length, "run")}` });
    const text = (x, y, value, cls, turn) => { const t = s("text", { x, y, class: cls || "", "text-anchor": turn ? "end" : "middle" }); if (turn) t.setAttribute("transform", `rotate(-45 ${x} ${y})`); t.textContent = value; svg.append(t); };
    runs.forEach((run, i) => {
      const v = of(run, metric), parts = folds(run, metric), wins = finite(best) && near(v, best), group = s("g", { class: wins ? "bar-best" : "bar-other" });
      const top = Math.min(Y(v), Y(0)), tall = Math.max(1, Math.abs(Y(v) - Y(0)));
      group.append(s("rect", { x: X(i) - size / 2, y: top, width: size, height: tall, rx: 3 }));
      let head = top;
      if (parts.length > 1) {
        const [a, z] = [Y(Math.min(...parts)), Y(Math.max(...parts))];
        head = Math.min(top, z);
        group.append(s("path", { class: "whisker", d: `M${X(i)} ${a}V${z}M${X(i) - 5} ${a}h10M${X(i) - 5} ${z}h10` }));
      }
      svg.append(withTip(group, run.label, [[fmt(v), parts.length ? `mean of ${parts.length} folds` : metricName(metric)], ...parts.map((f, k) => [fmt(f), `fold ${k + 1}`])]));
      text(X(i), head - 8, step < 56 ? compact(v) : fmt(v), wins ? "value best" : "value");
      if (tilt) text(X(i) + 4, floor + 16, short(run.label), "", true);
      else names[i].forEach((line, k) => text(X(i), floor + 20 + k * 16, line));
    });
    svg.append(s("line", { x1: inset, x2: inset + step * runs.length, y1: Y(0), y2: Y(0), class: "axis" }));
    return svg;
  }));
}

/* A long list starts short, so that what is below it stays close. */
const FEW = 20, COLUMNS = 4;
const more = (count, word, show) => h("p", { class: "all" }, h("button", { type: "button", onclick: show }, `Show all ${plural(count, word)}`));
let sorting = "rank"; // By rank, by the time a run finished, or by a metric.
let task = null; // Show one task only, or null for all.
const stateOf = (run) => {
  const state = run.state === "verified" ? run.record.status : run.reason;
  return state === "completed" ? null : h("span", { class: `state ${state === "running" ? "going" : "off"}` }, first(words(state || "unknown")));
};
const ended = (run) => run.record.finished_at || "";
function rankingTable(board, ranked) {
  const all = orderedMetrics(board, board.runs);
  let metrics = all, long = false, wide = false, discarded = false;
  const base = RUNS.get(board.baseline_run_id), trials = chapters(board);
  const best = new Map(all.map((metric) => [metric, bestOf(board, ranked, metric)]));
  const kinds = [...new Set(board.runs.map((run) => run.record.task))].sort();
  const holder = h("div", { class: "board" });
  const cell = (run, metric) => {
    const value = of(run, metric), top = best.get(metric);
    if (!finite(value)) return h("td", { class: "right sub" }, "–");
    const gap = change(board, metric, value, top), wins = run.rank !== null && finite(top) && near(value, top) && ranked.length > 1;
    return h("td", { class: "right num metric" + (metric === board.metric ? " main" : "") + (wins ? " best" : "") }, h("b", {}, fmt(value)),
      ranked.length > 1 ? h("span", {}, wins ? "Best" : run.rank === null || !gap || gap.text === "same" ? "" : gap.text) : null);
  };
  const about = (run) => {
    const same_recipe = run !== base && base && !changes(run, base).length;
    return run === base ? "Baseline" : found(board, run) || (!base ? recipe(run) : same_recipe ? `Same recipe as the baseline${isFolds(run) ? `, ${run.record.headline.fits} folds` : ""}` : pills(run, base));
  };
  const row = (run) => {
    const trial = trials.find((t) => t.run_ids.includes(run.id)), href = url(board, "run", run.id);
    return h("tr", { "data-row": run.id, class: board.name && run.rank === null ? "open out" : "open", onclick: opens(href) },
      h("td", { class: "pick" }, h("input", { type: "checkbox", "aria-label": `Select ${run.label} to compare`, checked: picked.has(run.id), "data-id": run.id,
        onchange: (e) => { e.target.checked ? choose(board, run.id) : picked.delete(run.id); tray(board); } })),
      board.name ? h("td", { class: "place num" }, run.place === null ? h("span", { "aria-label": "Not ranked" }, "–") : String(run.place)) : null,
      h("td", { class: "name" }, h("a", { href }, run.label), run.tied_for_first ? [" ", h("span", { class: "chip" }, "Tied for first")] : null, h("div", {}, about(run), board.name && run.rank === null ? `. ${reason(run)}` : ""), stateOf(run)),
      hasChecks(board) ? h("td", {}, checked(run)) : null,
      h("td", {}, first(words(run.record.task))),
      metrics.map((metric) => cell(run, metric)),
      h("td", { class: "right num" }, trial ? trialLink(board, trial, String(trial.number)) : "–"),
      h("td", { class: "right" }, run.record.backend ? first(words(run.record.backend)) : "–"),
      h("td", { class: "right num" }, took(run.record.duration_seconds) || "–"),
      h("td", { class: "right num" }, when(ended(run)) || "–"));
  };
  const draw = () => {
    const rest = all.filter((metric) => metric !== board.metric);
    const by = sorting === "done" || rest.includes(sorting) ? sorting : ranked.length ? "rank" : "done";
    const only = kinds.includes(task) ? task : null;
    const newest = [...board.runs].sort((a, b) => (ended(a) < ended(b) ? 1 : -1));
    const order = (by === "done" ? newest : by === "rank" ? board.runs : [...board.runs].sort((a, b) => {
      const [x, y] = [of(a, by), of(b, by)];
      return (a.rank === null) - (b.rank === null) || (finite(x) && finite(y) ? (wayOf(board, by) === "max" ? y - x : x - y) : finite(y) - finite(x));
    })).filter((run) => (!only || run.record.task === only) && (discarded || run.reason !== "abandoned"));
    const hidden = discarded ? 0 : board.runs.filter((run) => run.reason === "abandoned").length;
    // The first columns, and the one that the table is sorted by.
    metrics = wide || all.length <= COLUMNS + 1 ? all : all.filter((metric, i) => i < COLUMNS || metric === by);
    const shown = long || order.length <= FEW * 1.25 ? order : order.slice(0, FEW);
    const sorted = (key) => (by === key ? (key === "done" || wayOf(board, key) === "max" ? "descending" : "ascending") : null);
    holder.replaceChildren(
      h("div", { class: "controls" },
        ranked.length > 1 ? [h("span", { class: "sub small" }, "Sort by"), choices("Sort by", [["rank", "Rank"], ["done", "Completed"], ...rest.map((metric) => [metric, metricName(metric)])], by, (value) => { sorting = value; draw(); })] : null,
        kinds.length > 1 ? h("span", { class: "push" }, choices("Task", [[null, "All tasks"], ...kinds.map((kind) => [kind, first(words(kind))])], only, (value) => { task = value; draw(); })) : null),
      h("div", { class: "scroll" }, h("table", { class: "ranking", style: { "--n": metrics.length } },
        h("thead", {}, h("tr", {}, h("th", { class: "pick" }, h("span", { class: "hide" }, "Select")), board.name ? h("th", { class: "place", "aria-sort": by === "rank" ? "ascending" : null }, "#") : null, h("th", {}, "Run"), hasChecks(board) ? h("th", {}, "Checks") : null, h("th", {}, "Task"),
          metrics.map((metric) => h("th", { class: "right metric", "aria-sort": sorted(metric) }, metricName(metric))),
          h("th", { class: "right" }, "Experiment"), h("th", { class: "right" }, "Ran on"), h("th", { class: "right" }, "Time"), h("th", { class: "right", "aria-sort": sorted("done") }, "Completed"))),
        h("tbody", {}, shown.map(row)))),
      h("div", { class: "rest" }, shown.length < order.length ? more(order.length, "run", () => { long = true; draw(); }) : null, metrics.length < all.length ? more(all.length, "metric", () => { wide = true; draw(); }) : null,
        hidden ? h("p", { class: "all" }, h("button", { type: "button", onclick: () => { discarded = long = true; draw(); } }, `Show ${plural(hidden, "discarded run")}`)) : null),
      ranked.some((run, i) => i && run.rank === ranked[i - 1].rank) ? h("p", { class: "note" }, "Runs with equal scores are listed in the order they finished.") : "");
    tray(board);
  };
  draw();
  return holder;
}
/* Only runs of one table can be compared. */
function choose(board, id) {
  [...picked].filter((key) => RUNS.get(key).board !== board).forEach((key) => {
    picked.delete(key);
    const box = [...document.querySelectorAll("[data-id]")].find((node) => node.dataset.id === key);
    if (box) box.checked = false;
  });
  picked.add(id);
}

/* One metric of every ranked run that has scores by segment. The marks come with the data. */
let measure = null;
function segmentTable(board) {
  const { names, metrics, tables } = board.segments;
  const holder = h("div", {});
  let long = false;
  // A cell without a value has the same two lines, so that a row lines up.
  const cell = ({ value, best, tied }) => (!finite(value) ? h("td", { class: "right metric sub" }, h("b", {}, "–"), h("span", {}))
    : h("td", { class: "right num metric" + (best ? " best" : "") }, h("b", {}, fmt(value)), h("span", {}, best ? "Best" : tied ? "Tied" : "")));
  const head = (name, { rows }) => h("th", { class: "right metric" }, name, h("div", { class: "sub" }, finite(rows) ? plural(rows, "row") : "–"));
  const link = ({ id }) => h("a", { href: url(board, "run", id) }, RUNS.get(id).label);
  const draw = () => {
    const metric = metrics.includes(measure) ? measure : metrics[0], { direction, entries, not_scored: missing } = tables[metric];
    const shown = long || entries.length <= FEW * 1.25 ? entries : entries.slice(0, FEW);
    holder.replaceChildren(
      h("div", { class: "heading" }, h("h2", {}, "By segment"), choices("Metric", metrics.map((name) => [name, metricName(name)]), metric, (value) => { measure = value; draw(); })),
      entries.length ? h("div", { class: "scroll" }, h("table", { class: "ranking by-segment", style: { "--n": names.length + 1 } },
        h("thead", {}, h("tr", {}, h("th", { class: "place" }, "#"), h("th", {}, "Run"), head("All counted rows", entries[0].all), names.map(({ name }) => head(words(name), entries[0].segments[name])))),
        h("tbody", {}, shown.map((entry) => h("tr", {}, h("td", { class: "place num" }, String(RUNS.get(entry.id).place)), h("td", { class: "name" }, link(entry)),
          cell(entry.all), names.map(({ name }) => cell(entry.segments[name]))))))) : h("p", { class: "sub" }, "None yet."),
      shown.length < entries.length ? h("div", { class: "rest" }, more(entries.length, "run", () => { long = true; draw(); })) : "",
      missing.length ? h("p", { class: "note" }, "Not in the table: ", missing.map((row, i) => [i ? ", " : "", link(row), ` (${row.reason})`]), ".") : "",
      entries.length ? h("p", { class: "note" }, `${subtitle(board, metric, direction)}.`) : "");
  };
  draw();
  return h("section", {}, holder,
    h("details", {}, h("summary", {}, "Show the condition of each segment"), h("ul", { class: "steps" }, names.map(({ name, condition }) => h("li", {}, `${words(name)}: ${condition}`)))));
}
/* Every metric of one run, on the rows that count and on each segment */
const amount = (v) => (finite(v) ? tickText(Math.abs(v) >= 1000 ? Math.round(v) : +v.toPrecision(4)) : "–");
function runSegments(board, run) {
  if (!run.segments) return h("p", { class: "sub" }, `W&B has no scores by segment of this run for the segments of the file. Run ml segments to score it, or ml publish ${run.id} to send scores that are already saved. Then build the page again.`);
  const { names, metrics } = board.segments;
  const row = (name, part) => h("tr", {}, h("td", {}, name), [part.rows, part.actual, part.predicted].map((v) => h("td", {}, amount(v))),
    metrics.map((metric) => h("td", {}, finite(part.metrics[metric]) ? fmt(part.metrics[metric]) : "–")));
  return h("div", { class: "scroll" }, h("table", { class: "plain-table num" },
    h("thead", {}, h("tr", {}, ["Segment", "Rows", "Sum of the answer", "Sum of the forecast", ...metrics.map(metricName)].map((name) => h("th", {}, name)))),
    h("tbody", {}, row("All counted rows", run.segments.all), names.map(({ name }) => row(words(name), run.segments.segments[name])))));
}

/* A choice of all, open or concluded experiments, for one model */
let kept = "all";
function trialsView(model) {
  document.title = `${model.name}, experiments`;
  const all = studies(model).reverse(), closed = ({ trial }) => Boolean(trial.outcome);
  const views = { all, open: all.filter((study) => !closed(study)), closed: all.filter(closed) };
  const holder = h("div", { class: "board" });
  let long = false;
  const list = () => (long || views[kept].length <= FEW * 1.25 ? views[kept] : views[kept].slice(0, FEW));
  const row = ({ board, trial, runs }) => {
    const href = trialUrl(board, trial), kinds = [...new Set(runs.map((run) => run.record.task))];
    const scored = runs.filter((run) => board.metric && finite(of(run, board.metric))), top = bestOf(board, scored, board.metric);
    return h("tr", { class: "open", onclick: opens(href) },
      h("td", { class: "place num" }, String(trial.number)),
      h("td", { class: "name" }, h("a", { href }, question(trial)), h("div", {}, trial.outcome ? opening(trial.outcome.conclusion) : "No conclusion yet"), old(board) || !board.name ? h("div", {}, first(old(board) || `project ${board.project}`)) : null),
      h("td", {}, h("span", { class: `state ${!trial.outcome ? "going" : trial.outcome.status === "abandoned" ? "off" : "done"}` }, !trial.outcome ? "Open" : trial.outcome.status === "abandoned" ? "Stopped" : "Concluded")),
      h("td", {}, plural(runs.length, "run"), h("div", { class: "sub small" }, kinds.map(words).join(", "))),
      model.boards[0].metric ? h("td", { class: "right num" }, finite(top) ? fmt(top) : "–") : null,
      h("td", { class: "right num" }, when(trial.started_at)));
  };
  const draw = () => holder.replaceChildren(
    h("div", { class: "controls" }, choices("Experiments", [["all", `All ${all.length}`], ["open", `Open ${views.open.length}`], ["closed", `Concluded ${views.closed.length}`]], kept, (value) => { kept = value; draw(); })),
    views[kept].length ? h("div", { class: "scroll" }, h("table", { class: "ranking trials" },
      h("thead", {}, h("tr", {}, h("th", { class: "place" }, "#"), h("th", {}, "Question"), h("th", {}, "Status"), h("th", {}, "Runs"), model.boards[0].metric ? h("th", { class: "right" }, `Best ${inline(model.boards[0].metric)}`) : null, h("th", { class: "right" }, "Started"))),
      h("tbody", {}, list().map(row)))) : h("p", { class: "sub" }, "None yet."),
    list().length < views[kept].length ? more(views[kept].length, "experiment", () => { long = true; draw(); }) : "");
  draw();
  return [tabs(model, "experiments"), h("h1", {}, model.name), h("p", { class: "facts-line" }, "Each experiment asks one question and can have several runs. Open one to see its runs, charts and findings."), holder];
}

function log(written, entry) {
  const holder = h("div", {});
  const draw = (list) => holder.replaceChildren(h("div", { class: "log" }, list.map(entry)), list.length < written.length ? more(written.length, "entry", () => draw(written)) : "");
  draw(written.length <= FEW * 1.25 ? written : written.slice(0, FEW));
  return holder;
}
/* The logbook: what was learned and decided, newest first, for one model or for all */
function logbookView(model) {
  document.title = model ? `${model.name}, logbook` : "Logbook";
  const all = (model ? [model] : MODELS).flatMap(studies).map((study) => ({ ...study,
    notes: study.runs.flatMap((run) => run.findings.filter((item) => !item.superseded).map((item) => ({ run, item }))),
    date: (study.trial.outcome && study.trial.outcome.finished_at) || study.runs.map(ended).sort().pop() || study.trial.started_at }));
  const written = all.filter(({ trial, notes }) => trial.outcome || notes.length).sort((a, b) => (a.date < b.date ? 1 : -1));
  const entry = ({ board, trial, notes, date }) => h("article", { class: "entry" },
    h("div", { class: "side" }, h("p", {}, when(date)), model && !old(board) ? null : h("p", {}, [model ? null : modelOf(board).name, old(board)].filter(Boolean).join(", ")), h("p", {}, trialLink(board, trial, `Experiment ${trial.number}`))),
    h("div", {}, h("h3", {}, trialLink(board, trial, question(trial))), conclusion(board, trial),
      notes.length ? h("div", { class: "notes" }, h("h4", {}, notes.length > 1 ? "Findings" : "Finding"), notes.map(({ run, item }) =>
        h("p", {}, opening(item.conclusion), " ", h("a", { class: "small", href: url(board, "run", run.id) }, run.label)))) : null));
  const silent = all.length - written.length;
  return [tabs(model, "logbook"), h("h1", {}, model ? model.name : "All models"),
    h("p", { class: "facts-line" }, "What we learned and decided, newest first.", silent ? ` ${plural(silent, "experiment")} ${silent === 1 ? "has" : "have"} nothing written yet.` : ""),
    written.length ? log(written, entry) : h("p", { class: "note" }, "Nothing has been written yet.")];
}
/* The decision about a whole experiment. Someone writes it after reviewing the runs. */
function conclusion(board, trial) {
  const done = trial.outcome;
  if (!done) return h("p", { class: "decided sub" }, h("b", {}, "Open. "), "No conclusion has been sent yet.");
  const best = RUNS.get(done.best_run_id);
  return h("div", { class: "decided" },
    h("p", {}, h("b", {}, done.status === "abandoned" ? "Stopped. " : "Conclusion. "), done.conclusion),
    best ? h("p", { class: "sub" }, "Best run: ", h("a", { href: url(best.board, "run", best.id) }, best.label)) : null,
    done.next_experiment ? h("p", { class: "sub" }, h("b", {}, "Next: "), done.next_experiment) : null);
}

/* The runs in the order they started, with the best score so far as a line */
function movement(board, ranked, metric) {
  const shown = [...ranked].sort((a, b) => (a.record.started_at < b.record.started_at ? -1 : 1)).filter((run) => finite(of(run, metric))), way = wayOf(board, metric);
  const best = bestOf(board, ranked, metric);
  return h("figure", {}, h("h3", {}, metricName(metric)), h("p", { class: "sub small" }, subtitle(board, metric)), responsive((width) => {
    const left = 44, right = 8, up = 14, floor = 190, named = (width - left) / shown.length >= 84, height = floor + 44;
    const values = shown.flatMap((run) => [of(run, metric), ...folds(run, metric)]);
    const low = Math.min(...values), high = Math.max(...values), pad = (high - low || Math.abs(high) || 1) * 0.12;
    const step = (width - left - right) / shown.length;
    const X = (i) => left + step * (i + 0.5), Y = (v) => up + (1 - (v - low + pad) / (high - low + 2 * pad)) * (floor - up);
    const svg = s("svg", { viewBox: `0 0 ${width} ${height}`, height, role: "group", "aria-label": `${metricName(metric)} of ${plural(shown.length, "run")} over time` });
    const text = (x, y, value, anchor) => { const t = s("text", { x, y, "text-anchor": anchor }); t.textContent = value; svg.append(t); };
    ticks(low - pad, high + pad, 3).forEach((t) => { svg.append(s("line", { x1: left, x2: width - right, y1: Y(t), y2: Y(t), class: "grid" })); text(left - 10, Y(t) + 4, tickText(t), "end"); });
    if (way) {
      let so = null, d = "";
      shown.forEach((run, i) => {
        const v = of(run, metric), next = so === null ? v : way === "min" ? Math.min(so, v) : Math.max(so, v);
        d += so === null ? `M${X(i)} ${Y(v)}` : `H${X(i)}V${Y(next)}`;
        so = next;
      });
      svg.append(s("path", { d: `${d}H${width - right}`, class: "sofar" }));
    }
    shown.forEach((run, i) => {
      const v = of(run, metric), parts = folds(run, metric), group = s("g", { class: v === best ? "spot-best" : "spot-other" });
      if (parts.length > 1) group.append(s("path", { class: "whisker", d: `M${X(i)} ${Y(Math.min(...parts))}V${Y(Math.max(...parts))}` }));
      group.append(s("circle", { cx: X(i), cy: Y(v), r: 5 }), s("rect", { x: X(i) - Math.min(step, 60) / 2, y: up, width: Math.min(step, 60), height: floor - up, class: "touch" }));
      svg.append(withTip(group, run.label, [[fmt(v), parts.length ? `mean of ${parts.length} folds` : metricName(metric)], ...parts.map((f, k) => [fmt(f), `fold ${k + 1}`])]));
      if (named) wrap(run.label, Math.floor(step / 7)).forEach((line, k) => text(X(i), floor + 20 + k * 16, line, "middle"));
    });
    if (!named) { text(left, floor + 20, "Oldest", "start"); text(width - right, floor + 20, "Newest", "end"); }
    return svg;
  }));
}
const pieces = (label) => label.split(/(?<=[ -])/);
function wrap(label, most) {
  const lines = [""];
  // A name can break after a space or a hyphen.
  pieces(label).forEach((piece) => { const last = lines[lines.length - 1]; if (last && (last + piece).trim().length > most) lines.push(piece); else lines[lines.length - 1] = last + piece; });
  return lines.map((line) => line.trim());
}

/* One experiment: the question, what changed, the effect on every metric, and what was concluded */
function answer(board, run, base) {
  const list = orderedMetrics(board, [run]).filter((metric) => wayOf(board, metric)).map((metric) => change(board, metric, of(run, metric), of(base, metric))).filter(Boolean);
  if (!list.length) return null;
  const better = list.filter((c) => c.word === "better").length, worse = list.filter((c) => c.word === "worse").length;
  if (!better && !worse) return { tone: "even", text: `Same scores as ${base.label}` };
  const total = list.length, all = total === 1 ? "" : total === 2 ? "both metrics" : `all ${total} metrics`;
  if (better === total) return { tone: "up", text: all ? `Better on ${all}` : "Better" };
  if (worse === total) return { tone: "down", text: all ? `Worse on ${all}` : "Worse" };
  return { tone: "mixed", text: `Better on ${better} of ${total} metrics` };
}
const badge = (result) => (result ? h("span", { class: `badge ${result.tone}` }, result.text) : null);
function widest(board) {
  const all = board.runs.flatMap((run) => { const base = against(board, run); return base ? orderedMetrics(board, [run]).map((metric) => change(board, metric, of(run, metric), of(base, metric))) : []; });
  return Math.max(0.1, ...all.filter(Boolean).map((c) => c.share || 0));
}
function effects(board, run, base) {
  // One scale for the whole leaderboard. A change of 100% or more fills its side.
  const own = orderedMetrics(board, [run]).map((metric) => change(board, metric, of(run, metric), of(base, metric))).filter(Boolean);
  const most = Math.min(1, Math.max(widest(board), ...own.map((gap) => gap.share || 0)));
  return h("div", { class: "effects" },
    h("div", { class: "effect head", "aria-hidden": "true" }, h("span"), h("span"), h("span", { class: "sides" }, h("span", {}, "Worse"), h("span", {}, "Better"))),
    orderedMetrics(board, [run]).map((metric) => {
      const gap = change(board, metric, of(run, metric), of(base, metric));
      if (!gap) return null;
      const size = `${Math.min(1, (gap.share || 0) / most) * 50}%`;
      return h("div", { class: "effect" }, h("span", {}, metricName(metric)),
        h("span", { class: "num" }, h("span", { class: "sub" }, `${fmt(of(base, metric))} to `), h("b", {}, fmt(of(run, metric)))),
        h("span", { class: "beam" }, gap.word ? h("i", { class: gap.word, style: { width: size } }) : null),
        h("span", { class: `num right ${gap.word === "better" ? "good" : "sub"}` }, first(gap.text)));
    }));
}
function spread(board, run, base) {
  return h("div", { class: "rows" }, orderedMetrics(board, [run]).map((metric) => {
    const scale = scoreScale(base ? [run, base] : [run], metric);
    return h("div", { class: "row wide plain" }, h("span", {}, metricName(metric)), h("div", {}, strip(run, metric, scale, base ? of(base, metric) : null), axisTicks(scale)));
  }));
}
function chapter(board, trial) {
  const runs = trial.run_ids.map((id) => RUNS.get(id));
  const extra = trial.hypotheses.slice(1);
  const id = trial.label || (/^exp-[0-9a-f]{32}$/.test(trial.id || "") ? null : trial.id);
  const notes = runs.flatMap((run) => run.findings.map((item) => ({ run, item })));
  const tried = runs.map((run) => {
    const base = against(board, run), cv = chosenFolds(run).length > 1, output = taskOutput(board, run);
    const link = h("a", { href: url(board, "run", run.id) }, run.label);
    if (output) return h("div", { class: "try" }, h("p", { class: "who" }, link, h("span", { class: "sub" }, first(words(run.record.task)))), output);
    if (!base) return h("div", { class: "try" }, h("p", { class: "who" }, link, run.id === board.baseline_run_id ? h("span", { class: "chip" }, "Baseline") : null, run.rank === null ? h("span", { class: "sub" }, "Not ranked") : null),
      h("p", { class: "sub" }, recipe(run)),
      h("p", { class: "scores" }, orderedMetrics(board, [run]).map((metric) => h("span", {}, metricName(metric), " ", h("b", { class: "num" }, fmt(of(run, metric)))))));
    const fair = comparable(run, base);
    return h("div", { class: "try" },
      h("p", { class: "who" }, link, cv ? h("span", { class: "badge even" }, `Spread over ${chosenFolds(run).length} folds`) : fair ? badge(answer(board, run, base)) : null, run.rank === null ? h("span", { class: "sub" }, reason(run)) : null),
      pills(run, base, 5) || h("p", { class: "sub" }, cv ? `Same recipe as ${base.label}. Each fold trains on part of the rows, so expect slightly worse scores.` : `Same recipe as ${base.label}.`),
      cv ? [spread(board, run, base), h("p", { class: "sub small" }, `Hollow dots are folds, the solid dot is their mean, and the dashed line is ${base.label}.`)]
        : fair ? ((answer(board, run, base) || {}).tone === "even" ? null : effects(board, run, base)) : h("p", { class: "sub" }, run.state === "verified" ? `Scored on different test rows than ${base.label}, so the two cannot be compared.` : reason(run) + "."));
  });
  const facts = [`Experiment ${trial.number}`, when(trial.started_at), plural(runs.length, "run"), id].filter(Boolean).join(", ");
  return h("section", { class: "chapter" },
    h("header", {}, h("h1", {}, question(trial)), h("p", { class: "facts-line" }, facts),
      extra.map((text) => h("p", { class: "also" }, text)), conclusion(board, trial)),
    h("div", { class: "result" },
      h("div", {}, tried, runs.length > 1 ? h("p", { class: "more" }, h("a", { class: "button", href: compareUrl(board, runs.slice(0, LIMIT).map((run) => run.id)) }, `Compare these ${runs.length > LIMIT ? `first ${LIMIT} ` : ""}runs`)) : null),
      h("div", { class: "found" }, h("h4", {}, notes.length > 1 ? "Findings" : "Finding"),
        notes.length ? notes.map(({ run, item }) => finding(item, runs.length > 1 ? h("p", { class: "sub small" }, `About ${run.label}`) : null)) : h("p", { class: "sub" }, "No finding has been written yet."))));
}
function finding(item, about) {
  return h("div", { class: "finding" + (item.superseded ? " old" : "") }, about || null,
    h("p", { class: "said" }, item.superseded ? "Replaced by a later finding. " : "", item.conclusion || "No conclusion was written."),
    item.next_step ? h("p", { class: "next" }, h("b", {}, "Try next: "), item.next_step) : null,
    item.author ? h("p", { class: "sub small" }, `Written by ${item.author}`) : null);
}
function tray(board) {
  const node = document.querySelector(".tray");
  const runs = board ? board.runs.filter((run) => picked.has(run.id)) : [];
  document.querySelectorAll("[data-row]").forEach((row) => row.classList.toggle("on", picked.has(row.dataset.row)));
  document.querySelectorAll("[data-id]").forEach((box) => { box.disabled = !box.checked && runs.length >= LIMIT; });
  node.hidden = !runs.length;
  if (!runs.length) return;
  node.replaceChildren(
    h("span", {}, runs.length === 1 ? `${runs[0].label} selected. Pick another to compare.` : `${plural(runs.length, "run")} selected${runs.length === LIMIT ? ", the most at once" : ""}`),
    h("button", { type: "button", onclick: () => { picked.clear(); route(); } }, "Clear"),
    runs.length > 1 ? h("button", { type: "button", class: "go", onclick: () => { location.hash = compareUrl(board, runs.map((r) => r.id)); } }, "Compare") : null);
}

/* Charts */
function responsive(draw) {
  const node = h("div", { class: "plot" });
  let width = 0;
  new ResizeObserver(([entry]) => {
    const next = Math.round(entry.contentRect.width);
    if (next && next !== width) { width = next; node.replaceChildren(draw(width)); }
  }).observe(node);
  return node;
}
const nearest = (xs, x) => xs.reduce((a, b) => (Math.abs(b - x) < Math.abs(a - x) ? b : a));
/* Lines are {label, color, points: Map}. Fits of one run share its label and color. */
function lineChart(title, lines) {
  const xs = [...new Set(lines.flatMap((l) => [...l.points.keys()]))].sort((a, b) => a - b);
  const ys = lines.flatMap((l) => [...l.points.values()]);
  return h("figure", { style: { margin: 0 } }, h("h3", {}, title), responsive((width) => {
    const height = 260, left = 52, right = 14, top = 12, bottom = 40;
    const low = Math.min(...ys), high = Math.max(...ys), pad = (high - low || 1) * 0.05;
    const from = low >= 0 && low - pad < 0 ? 0 : low - pad, to = high + pad;
    const x0 = xs[0], x1 = xs[xs.length - 1];
    const X = (v) => left + ((v - x0) / (x1 - x0 || 1)) * (width - left - right);
    const Y = (v) => top + (1 - (v - from) / (to - from)) * (height - top - bottom);
    const svg = s("svg", { viewBox: `0 0 ${width} ${height}`, height, role: "img", tabindex: 0 });
    svg.setAttribute("aria-label", `${title}. ${lines.map((l) => `${l.label} ends at ${fmt([...l.points.values()].pop())}`).join(". ")}`);
    const text = (x, y, value, anchor) => { const t = s("text", { x, y, "text-anchor": anchor }); t.textContent = value; svg.append(t); };
    ticks(from, to, 4).forEach((t) => {
      svg.append(s("line", { x1: left, x2: width - right, y1: Y(t), y2: Y(t), stroke: "var(--line)" }));
      text(left - 8, Y(t) + 4, tickText(t), "end");
    });
    svg.append(s("line", { x1: left, x2: width - right, y1: height - bottom, y2: height - bottom, stroke: "var(--axis)" }));
    ticks(x0, x1, 5).filter(Number.isInteger).forEach((t) => text(X(t), height - bottom + 18, tickText(t), "middle"));
    text((left + width - right) / 2, height - 4, "iteration", "middle");
    lines.forEach((l) => {
      const d = [...l.points].map(([x, y], i) => `${i ? "L" : "M"}${X(x).toFixed(1)} ${Y(y).toFixed(1)}`).join("");
      const path = s("path", { d, fill: "none", "stroke-width": l.thin ? 1.25 : 2, "stroke-linejoin": "round", "stroke-linecap": "round", opacity: l.thin ? 0.7 : 1 });
      path.style.stroke = l.color;
      svg.append(path);
    });
    const hair = s("line", { y1: top, y2: height - bottom, stroke: "var(--muted)", visibility: "hidden" });
    svg.append(hair);
    const point = (x, cx, cy) => {
      hair.setAttribute("x1", X(x)); hair.setAttribute("x2", X(x)); hair.setAttribute("visibility", "visible");
      const groups = new Map();
      lines.forEach((l) => { if (l.points.has(x)) groups.set(l.label, [...(groups.get(l.label) || []), l]); });
      showTip(cx, cy, `Iteration ${x}`, [...groups].map(([label, group]) => [
        fmt(group.reduce((sum, l) => sum + l.points.get(x), 0) / group.length), group.length > 1 ? `${label}, mean of ${group.length} fits` : label, group[0].color]));
    };
    let current = xs.length - 1;
    const off = () => { hair.setAttribute("visibility", "hidden"); hideTip(); };
    const focus = () => { const box = svg.getBoundingClientRect(); point(xs[current], box.left + X(xs[current]), box.top + 60); };
    svg.addEventListener("pointermove", (e) => {
      const px = e.clientX - svg.getBoundingClientRect().left;
      const x = nearest(xs, x0 + ((px - left) / (width - left - right)) * (x1 - x0));
      current = xs.indexOf(x);
      point(x, e.clientX, e.clientY);
    });
    svg.addEventListener("pointerleave", off);
    svg.addEventListener("focus", focus);
    svg.addEventListener("blur", off);
    svg.addEventListener("keydown", (e) => {
      const move = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
      if (!move) return;
      e.preventDefault();
      current = Math.max(0, Math.min(xs.length - 1, current + move * Math.max(1, Math.round(xs.length / 50))));
      focus();
    });
    return svg;
  }), curveTable(lines, xs));
}
function curveTable(lines, xs) {
  const step = Math.max(1, Math.ceil(xs.length / 12));
  const rows = xs.filter((x, i) => i % step === 0 || i === xs.length - 1);
  return h("details", {}, h("summary", { class: "small" }, "Show as a table"), h("div", { class: "scroll" }, h("table", { class: "plain-table num" },
    h("thead", {}, h("tr", {}, h("th", {}, "Iteration"), lines.map((l) => h("th", {}, l.name || l.label)))),
    h("tbody", {}, rows.map((x) => h("tr", {}, h("td", {}, String(x)), lines.map((l) => h("td", {}, l.points.has(x) ? fmt(l.points.get(x)) : ""))))))));
}
const legend = (items, dots) => h("ul", { class: "legend" + (dots ? " dots" : "") }, items.map(([label, c]) => h("li", { style: { "--c": c } }, label)));
const points = (curve) => new Map(curve.x.map((x, i) => [x, curve.y[i]]));

/* Equal marks cover each other, so the page names their runs. */
const twins = (runs, value) => runs.filter((run) => runs.some((other) => other !== run && same(value(run), value(other)))).map((run) => run.label);
function curvesFor(runs, colors) {
  const saved = runs.flatMap((run, i) => run.curves.map((curve) => ({ run, curve, color: colors[i] })));
  if (!saved.length) return h("p", { class: "sub" }, runs.length > 1 ? "None of these runs saved a training curve." : "This run saved no training curve.");
  const single = runs.length === 1;
  const splits = [...new Set(saved.map((c) => c.curve.split))];
  const groups = new Map();
  saved.forEach((item) => {
    const key = single ? item.curve.metric : `${item.curve.metric}, ${item.curve.split} rows`;
    groups.set(key, [...(groups.get(key) || []), item]);
  });
  const missing = runs.filter((run) => !run.curves.length).map((run) => run.label);
  const equal = twins(runs.filter((run) => run.curves.length), (run) => run.curves);
  return [
    splits.length === 1 && splits[0] === "train" ? h("p", { class: "sub" }, "Error on the training rows only. No validation curve was saved, so this cannot show overfitting.") : null,
    missing.length ? h("p", { class: "sub" }, `No curve was saved for ${missing.join(", ")}.`) : null,
    equal.length ? h("p", { class: "sub" }, `${equal.join(" and ")} have the same curve, so only one line is visible.`) : null,
    single ? (splits.length > 1 ? legend(splits.map((name, i) => [`${name} rows`, color(i)])) : null) : legend(runs.map((run, i) => [run, i]).filter(([run]) => run.curves.length).map(([run, i]) => [run.label, colors[i]])),
    h("div", { class: "charts" }, [...groups].map(([title, items]) => lineChart(title, items.map(({ run, curve, color: c }) => ({
      label: single ? `${curve.split} rows` : run.label,
      name: (single ? `${curve.split} rows` : run.label) + (curve.fit ? `, ${curve.fit}` : ""),
      color: single ? color(splits.indexOf(curve.split)) : c, thin: Boolean(curve.fit), points: points(curve),
    }))))),
  ];
}

const unit = (importance) => (importance.scale === "percent" ? "%" : "");
function importanceFor(runs, colors) {
  const has = runs.map((run, i) => [run, colors[i]]).filter(([run]) => run.importance && Object.keys(run.importance.values).length);
  if (!has.length) return h("p", { class: "sub" }, runs.length > 1 ? "None of these runs saved feature importance." : "This run saved no feature importance.");
  const names = [...new Set(has.flatMap(([run]) => Object.keys(run.importance.values)))];
  const top = (name) => Math.max(...has.map(([run]) => Math.abs(run.importance.values[name] || 0)));
  names.sort((a, b) => top(b) - top(a));
  const max = top(names[0]) || 1;
  const holder = h("div", { class: "rows" });
  const at = (v) => `${(Math.abs(v) / max) * 100}%`;
  const row = (name) => {
    const values = has.map(([run, c]) => [run, c, run.importance.values[name]]);
    const track = h("div", { class: "track" });
    if (has.length === 1) {
      const v = values[0][2];
      track.append(h("i", { class: "fill", style: { width: at(v) } }), h("b", { class: "num", style: { left: at(v) } }, v.toFixed(1) + unit(has[0][0].importance)));
    } else {
      const own = values.map(([, , v]) => v).filter(finite).map(Math.abs);
      track.append(h("i", { class: "rail" }), h("i", { class: "span", style: { left: at(Math.min(...own)), width: `calc(${at(Math.max(...own))} - ${at(Math.min(...own))})` } }));
      values.forEach(([, c, v]) => finite(v) && track.append(h("i", { class: "dot", style: { left: at(v), "--c": c } })));
      withTip(track, name, values.map(([run, c, v]) => [finite(v) ? v.toFixed(2) + unit(run.importance) : "not used", run.label, c]));
    }
    return h("div", { class: "row" }, h("span", {}, name), track);
  };
  const draw = (all) => {
    holder.replaceChildren(...names.slice(0, all ? names.length : 12).map(row));
    if (has.length > 1) holder.append(h("div", { class: "row" }, h("span", {}), h("div", { class: "ticks num" }, ticks(0, max, 5).map((t) => h("span", { style: { left: at(t) } }, tickText(t) + unit(has[0][0].importance))))));
    if (names.length > 12) holder.append(h("p", { style: { "margin-top": "10px" } }, h("button", { type: "button", class: "link", onclick: () => draw(!all) }, all ? "Show the top 12" : `Show all ${names.length} features`)));
  };
  draw(false);
  const missing = runs.filter((run) => !has.some(([r]) => r === run)).map((run) => run.label);
  const equal = twins(has.map(([run]) => run), (run) => run.importance.values);
  return [
    h("p", { class: "sub" }, "How much each feature moved the predictions, as a share of the total. It says what the model used, not what causes the result."),
    missing.length ? h("p", { class: "sub" }, `Not saved for ${missing.join(", ")}.`) : null,
    equal.length ? h("p", { class: "sub" }, `${equal.join(" and ")} have the same values, so only one dot is visible.`) : null,
    has.length > 1 ? legend(has.map(([run, c]) => [run.label, c]), true) : null, holder,
    has.length > 1 ? h("details", {}, h("summary", { class: "small" }, "Show as a table"), h("div", { class: "scroll" }, h("table", { class: "plain-table num" },
      h("thead", {}, h("tr", {}, h("th", {}, "Feature"), has.map(([run]) => h("th", {}, run.label)))),
      h("tbody", {}, names.map((name) => h("tr", {}, h("td", {}, name), has.map(([run]) => h("td", {}, finite(run.importance.values[name]) ? run.importance.values[name].toFixed(2) : "")))))))) : null,
  ];
}

const testMetrics = (runs) => [...new Set(runs.flatMap((run) => Object.keys(run.record.metrics)))].filter((k) => k.startsWith("test/")).map((k) => k.slice(5));
function orderedMetrics(board, runs) {
  return testMetrics(runs).sort((a, b) => (b === board.metric) - (a === board.metric) || a.localeCompare(b));
}
function foldsFor(board, runs, colors) {
  if (!runs.some((run) => run.folds.length)) return h("p", { class: "sub" }, "Only cross-validation saves fold scores, and " + (runs.length > 1 ? "none of these runs used it." : "this run did not use it."));
  return [
    h("p", { class: "sub" }, "Each hollow dot is one fold on the test rows. The solid dot is the run's score."),
    h("div", { class: "charts" }, orderedMetrics(board, runs).map((metric) => {
      const scale = scoreScale(runs, metric);
      return h("div", {}, h("h3", {}, metricName(metric)), h("div", { class: "rows" },
        runs.map((run, i) => finite(run.record.metrics["test/" + metric]) ? h("div", { class: "row wide plain" }, h("span", {}, run.label), strip(run, metric, scale, null, colors[i])) : null),
        h("div", { class: "row plain" }, h("span", {}), axisTicks(scale, true))));
    })),
    h("details", {}, h("summary", { class: "small" }, "Show every fold as a table"), runs.filter((run) => run.folds.length).map((run) => {
      const keys = Object.keys(run.folds[0]).filter((k) => !(k === "point_id" && new Set(run.folds.map((f) => f.point_id)).size === 1));
      return h("div", { class: "scroll" }, h("table", { class: "plain-table num" }, h("caption", { class: "small", style: { "text-align": "left", "padding-top": "14px" } }, run.label),
        h("thead", {}, h("tr", {}, keys.map((k) => h("th", {}, words(k.replace("/", " ")))))),
        h("tbody", {}, run.folds.map((row) => h("tr", {}, keys.map((k) => h("td", {}, k === "fold" ? String(row[k] + 1) : finite(row[k]) && !Number.isInteger(row[k]) ? fmt(row[k]) : String(row[k] ?? ""))))))));
    })),
  ];
}

/* What a search or diagnostic task found, drawn from the table that the task saved */
const LABELS = { fraction: "Share of the training rows", window_days: "Days of training data", n_features: "Number of features" };
const lastPart = (path) => words(String(path).split(".").pop());
function searched(run) {
  const { curve, trials, selection } = run.results;
  if (curve && curve.length) {
    const key = ["fraction", "window_days"].find((name) => name in curve[0]);
    return key ? { rows: curve, key, name: LABELS[key], what: key === "fraction" ? "share of the rows" : "window" } : { rows: curve, key: "value", name: first(lastPart(curve[0].parameter)), what: lastPart(curve[0].parameter) };
  }
  if (selection && selection.length) return { rows: [...selection].reverse(), key: "n_features", name: LABELS.n_features, what: "number of features" };
  if (trials && trials.length) return { rows: trials, key: "trial", name: "Trial", what: "trial" };
  return null;
}
const searchedParameters = (rows) => Object.keys(rows[0]).filter((k) => !["point_id", "trial", "selected"].includes(k) && !/^(validation|std)\//.test(k));
const cellText = (v) => (v === null || v === undefined ? "" : finite(v) && !Number.isInteger(v) ? String(+v.toPrecision(6)) : String(v));
const chosenText = (it) => {
  const row = it.rows.find((x) => x.selected);
  if (!row) return null;
  return it.key === "trial" ? searchedParameters(it.rows).map((k) => `${lastPart(k)} ${cellText(row[k])}`).join(", ") : it.key === "fraction" ? `${+(row.fraction * 100).toPrecision(4)}% of the rows` : it.key === "window_days" ? plural(row.window_days, "day") : it.key === "n_features" ? plural(row.n_features, "feature") : `${it.what} ${cellText(row[it.key])}`;
};
/* One line for tables: what was tried and what came out */
function found(board, run) {
  const it = searched(run);
  if (it) {
    const values = it.rows.map((row) => cellText(row[it.key]));
    const tried = it.key === "trial" ? plural(values.length, "trial") : `Tried ${it.what} ${values.length > 5 ? `${values[0]} to ${values[values.length - 1]}` : values.join(", ")}`;
    return `${tried}. ${/learning_curves/.test(run.record.task) ? "Scored at" : "Chose"} ${chosenText(it)}`;
  }
  return run.results.diagnostics ? "Checks if the training and test rows look alike" : null;
}
/* The chosen value is filled. Whiskers are one standard deviation between folds. */
function searchChart(board, run, it, metric) {
  const rows = it.rows.filter((row) => finite(row[`validation/${metric}`])), joined = it.key !== "trial";
  const xs = rows.map((row) => row[it.key]), numeric = xs.every(finite), low = Math.min(...xs), high = Math.max(...xs);
  const scaled = numeric && joined && it.key !== "value" && high > low;
  const way = wayOf(board, metric);
  return h("figure", {}, h("h3", {}, metricName(metric)), h("p", { class: "sub small" }, `Validation rows. ${way ? `${way === "min" ? "Lower" : "Higher"} is better` : "Neither side is marked as better"}`), responsive((width) => {
    const left = 54, right = 18, up = 14, floor = 210, height = 262;
    const mean = (row) => row[`validation/${metric}`], std = (row) => row[`std/${metric}`] || 0;
    const values = rows.flatMap((row) => [mean(row) - std(row), mean(row) + std(row)]);
    const from = Math.min(...values), to = Math.max(...values), pad = (to - from || Math.abs(to) || 1) * 0.1;
    const step = (width - left - right) / rows.length;
    const X = (i) => (scaled ? left + 16 + ((xs[i] - low) / (high - low)) * (width - left - right - 32) : left + step * (i + 0.5));
    const Y = (v) => up + (1 - (v - from + pad) / (to - from + 2 * pad)) * (floor - up);
    const svg = s("svg", { viewBox: `0 0 ${width} ${height}`, height, role: "group", "aria-label": `${metricName(metric)} by ${it.name}` });
    const text = (x, y, value, anchor, cls) => { const t = s("text", { x, y, "text-anchor": anchor, class: cls || "" }); t.textContent = value; svg.append(t); };
    ticks(from - pad, to + pad, 4).forEach((t) => { svg.append(s("line", { x1: left, x2: width - right, y1: Y(t), y2: Y(t), class: "grid" })); text(left - 10, Y(t) + 4, tickText(t), "end"); });
    if (joined) svg.append(s("path", { d: rows.map((row, i) => `${i ? "L" : "M"}${X(i)} ${Y(mean(row))}`).join(""), class: "joined" }));
    let edge = -Infinity;
    rows.forEach((row, i) => {
      const group = s("g", { class: row.selected ? "spot-best" : "spot-other" }), label = it.key === "fraction" ? `${+(xs[i] * 100).toPrecision(4)}%` : cellText(xs[i]);
      if (std(row)) group.append(s("path", { class: "whisker", d: `M${X(i)} ${Y(mean(row) - std(row))}V${Y(mean(row) + std(row))}M${X(i) - 4} ${Y(mean(row) - std(row))}h8M${X(i) - 4} ${Y(mean(row) + std(row))}h8` }));
      group.append(s("circle", { cx: X(i), cy: Y(mean(row)), r: row.selected ? 6 : 5 }), s("rect", { x: X(i) - Math.min(step, 44) / 2, y: up, width: Math.min(step, 44), height: floor - up, class: "touch" }));
      const extra = it.key === "trial" ? searchedParameters(rows).map((k) => [cellText(row[k]), lastPart(k)]) : [];
      svg.append(withTip(group, `${it.name} ${label}`, [[fmt(mean(row)), "mean of the folds"], ...(std(row) ? [[fmt(std(row)), "spread between folds"]] : []), ...extra]));
      const half = label.length * 3.8;
      if (X(i) - half > edge + 6) { text(X(i), floor + 20, label, "middle", row.selected ? "value" : ""); edge = X(i) + half; }
    });
    svg.append(s("line", { x1: left, x2: width - right, y1: floor, y2: floor, class: "axis" }));
    text((left + width - right) / 2, height - 6, it.name, "middle");
    return svg;
  }));
}
/* Says whether the winner is clear, using the spread between folds */
function searchVerdict(board, run, it) {
  const metric = run.record.headline ? run.record.headline.metric : board.metric, way = wayOf(board, metric), pick = it.rows.find((row) => row.selected);
  if (!pick || !metric || !finite(pick[`validation/${metric}`])) return null;
  const score = `${inline(metric)} of ${fmt(pick[`validation/${metric}`])} on the validation rows`;
  if (/learning_curves/.test(run.record.task)) return `The test score uses ${chosenText(it)}, with a ${score}.`;
  const others = it.rows.filter((row) => row !== pick && finite(row[`validation/${metric}`])).map((row) => Math.abs(row[`validation/${metric}`] - pick[`validation/${metric}`]));
  const close = way && others.length && Math.min(...others) < (pick[`std/${metric}`] || 0);
  return `Best: ${chosenText(it)}, with a ${score}.${close ? " The next one is closer than the spread between folds, so this does not settle it." : ""}`;
}
function plainTable(rows, columns) {
  return h("details", {}, h("summary", { class: "small" }, "Show as a table"), h("div", { class: "scroll" }, h("table", { class: "plain-table num" },
    h("thead", {}, h("tr", {}, columns.map(([, name]) => h("th", {}, name)))),
    h("tbody", {}, rows.map((row) => h("tr", {}, columns.map(([key]) => h("td", {}, key === "selected" ? (row[key] ? "Chosen" : "") : /^(validation|std)\//.test(key) ? (finite(row[key]) ? fmt(row[key]) : "") : cellText(row[key])))))))));
}
function taskOutput(board, run) {
  const it = searched(run);
  if (it) {
    const metrics = Object.keys(it.rows[0]).filter((k) => k.startsWith("validation/")).map((k) => k.slice(11)).sort((a, b) => (b === board.metric) - (a === board.metric) || a.localeCompare(b));
    const inputs = it.key === "trial" ? ["trial", ...searchedParameters(it.rows)] : [it.key];
    return h("div", { class: "output" }, h("p", {}, searchVerdict(board, run, it)),
      h("div", { class: "charts" }, metrics.map((metric) => searchChart(board, run, it, metric))),
      h("p", { class: "sub small under" }, "The filled dot is the chosen one. Whiskers show one standard deviation between folds."),
      it.key === "n_features" ? removed(it.rows) : null,
      plainTable(it.rows, [...inputs.map((k) => [k, k === it.key ? it.name : first(lastPart(k))]), ...metrics.flatMap((m) => [[`validation/${m}`, metricName(m)], [`std/${m}`, `${metricName(m)} spread`]]), ["selected", ""]]));
  }
  return run.results.diagnostics ? drift(run) : null;
}
/* Features that each step of the elimination dropped */
function removed(rows) {
  const steps = [...rows].reverse().map((row) => ({ count: row.n_features, names: JSON.parse(row.features) }));
  return h("details", {}, h("summary", { class: "small" }, "Show the features that each step removed"), h("ul", { class: "steps" }, steps.slice(1).map((step, i) => h("li", {}, `${step.count} left: removed ${steps[i].names.filter((name) => !step.names.includes(name)).join(", ")}`))));
}
/* Can a model tell the training rows from the test rows? 0.5 means that it cannot. */
function drift(run) {
  const auc = run.record.metrics["validation/roc_auc"], rows = (run.results.drift || []).filter((row) => finite(row.distance)).sort((a, b) => b.distance - a.distance);
  const parts = run.results.diagnostics.map((row) => row["validation/roc_auc"]).filter(finite);
  const top = rows.slice(0, 12), max = Math.max(...top.map((row) => row.distance), 0.0001);
  return h("div", { class: "output" },
    finite(auc) ? h("p", {}, `A model told training rows from test rows with a ROC AUC of ${fmt(auc)}${parts.length > 1 ? ` (folds from ${fmt(Math.min(...parts))} to ${fmt(Math.max(...parts))})` : ""}. At 0.5 it cannot tell them apart, and at 1 they are completely different.`) : null,
    top.length ? [h("h3", { class: "gap" }, "Features that differ the most"), h("p", { class: "sub small" }, "Distance between the training and test values, from 0 to 1"),
      h("div", { class: "rows" }, top.map((row) => h("div", { class: "row" }, h("span", {}, row.feature), h("div", { class: "track" }, h("i", { class: "fill", style: { width: `${(row.distance / max) * 100}%` } }), h("b", { class: "num", style: { left: `${(row.distance / max) * 100}%` } }, row.distance.toFixed(2)))))),
      plainTable(rows, [["feature", "Feature"], ["distance", "Distance"], ["train_missing", "Missing in training"], ["test_missing", "Missing in test"]])] : null);
}

/* Compare view */
function compareView(board, runs) {
  document.title = `Compare ${runs.map((r) => r.label).join(" and ")}`;
  picked.clear();
  runs.forEach((run) => picked.add(run.id));
  const base = runs[0];
  const colors = runs.map((_, i) => color(i));
  const ids = runs.map((run) => run.id);
  const others = board.runs.filter((run) => !ids.includes(run.id));
  const columns = (...body) => h("div", { class: "scroll" }, h("table", { class: "columns", style: { "--n": runs.length } },
    h("colgroup", {}, h("col"), runs.map(() => h("col"))), body));
  const head = (actions) => h("thead", {}, h("tr", { class: "head" }, h("th", {}), runs.map((run, i) => h("th", { scope: "col", style: { "--c": colors[i] } },
    h("a", { href: url(board, "run", run.id) }, run.label),
    actions ? h("span", {}, run.rank !== null ? `Number ${run.place}. ${fitted(run)}` : `Not ranked. ${fitted(run)}`) : null,
    actions ? [i ? h("button", { type: "button", class: "link", onclick: () => { location.hash = compareUrl(board, [run.id, ...ids.filter((id) => id !== run.id)]); } }, "Use as base") : h("span", {}, "The base for the comparison"),
      runs.length > 2 ? h("button", { type: "button", class: "link", onclick: () => { location.hash = compareUrl(board, ids.filter((id) => id !== run.id)); } }, "Remove") : null] : null))));
  const metricRow = (name) => {
    const [split, ...rest] = name.split("/"), metric = rest.join("/");
    return h("tr", {}, h("th", { scope: "row" }, metricName(metric), split === "test" && metric === board.metric ? h("small", { class: "sub", style: { display: "block" } }, "Decides the ranking") : null),
      runs.map((run) => {
        const v = run.record.metrics[name], b = base.record.metrics[name];
        if (!finite(v)) return h("td", { class: "sub" }, "not saved");
        let change = run === base ? h("small", {}, "Base") : null;
        if (run !== base && finite(b)) {
          const word = verdict(board, metric, v - b);
          change = split === "test" && !comparable(run, base) ? h("small", { class: "sub" }, "different test rows")
            : near(v, b) ? h("small", { class: "sub" }, "the same")
              : h("small", { class: word === "better" ? "good" : "sub" }, `${signed(v - b)}${word ? ` ${word}` : ""}`);
        }
        const values = runs.map((other) => other.record.metrics[name]).filter(finite), way = wayOf(board, metric);
        const fair = way && split === "test" && values.length > 1 && runs.every((other) => comparable(other, base));
        const best = fair && near(v, way === "min" ? Math.min(...values) : Math.max(...values));
        return h("td", { class: "value num" + (best ? " best" : "") }, h("b", {}, fmt(v)), change);
      }));
  };
  const metrics = [...new Set(runs.flatMap((run) => Object.keys(run.record.metrics)))];
  const first = (k) => (k === "test/" + board.metric ? 0 : 1);
  const splitRows = (split) => metrics.filter((k) => k.startsWith(split + "/")).sort((a, b) => first(a) - first(b) || a.localeCompare(b));
  const validation = splitRows("validation");
  const questions = new Set(runs.map((run) => run.record.hypothesis));
  const excluded = runs.filter((run) => run.rank === null), ranked = runs.filter((run) => run.rank !== null);
  return [
    h("nav", { class: "path", "aria-label": "Where this comparison belongs" }, h("a", { href: url(board) }, "Leaderboard"), h("a", { href: url(board) }, modelOf(board).name), h("span", {}, "Compare")),
    h("h1", {}, `Compare ${plural(runs.length, "run")}`),
    h("div", { class: "duels" }, runs.slice(1).map((run, i) => {
      const fair = comparable(run, base), alike = Boolean(isFolds(run)) === Boolean(isFolds(base));
      return h("section", { class: "duel" },
        h("p", { class: "who" }, h("b", {}, run.label), " against ", h("b", {}, base.label), !fair ? null : alike ? badge(answer(board, run, base)) : h("span", { class: "badge even" }, "Folds against one fit")),
        pills(run, base, 5) || h("p", { class: "sub" }, alike ? "The same recipe." : "The same recipe, but each fold trains on fewer rows. The gap is not a verdict."),
        fair ? effects(board, run, base) : h("p", { class: "sub" }, "Scored on different test rows, so the two cannot be compared."));
    })),
    cautions(board, runs),
    excluded.map((run) => h("p", { class: "note" }, `${run.label} is not ranked. ${reason(run)}.`)),
    others.length && runs.length < LIMIT ? h("div", { class: "bar" }, h("label", {}, "Add a run ", h("select", { onchange: (e) => { if (e.target.value) location.hash = compareUrl(board, [...ids, e.target.value]); } },
      h("option", { value: "" }, "Choose"), others.map((run) => h("option", { value: run.id }, `${run.label}${run.place ? `, number ${run.place}` : ", not ranked"}`))))) : null,
    h("h2", {}, "Scores"),
    columns(head(true), h("tbody", {}, h("tr", { class: "group" }, h("th", { colspan: runs.length + 1 }, "On the test rows")), splitRows("test").map(metricRow),
      validation.length ? [h("tr", { class: "group" }, h("th", { colspan: runs.length + 1 }, "On the validation rows")), validation.map(metricRow)] : null)),
    board.segments && ranked.length ? [h("h2", {}, "Scores by segment"), ranked.map((run) => h("div", { class: "one-run" }, h("h3", {}, run.label), runSegments(board, run)))] : null,
    h("h2", {}, "Settings that differ"),
    settingsSection(runs, columns, head),
    h("h2", {}, "Findings"),
    questions.size === 1 && base.record.hypothesis ? h("p", { class: "sub" }, `The question was: ${base.record.hypothesis}`) : null,
    columns(head(false), h("tbody", {}, h("tr", {}, h("th", { scope: "row" }, "What was concluded"), runs.map((run) => h("td", {}, run.findings.length ? run.findings.map((item) => finding(item)) : h("span", { class: "sub" }, "No finding yet")))),
      questions.size > 1 ? h("tr", {}, h("th", { scope: "row" }, "Question"), runs.map((run) => h("td", { class: "small" }, run.record.hypothesis || "Not saved"))) : null)),
    h("h2", {}, "Fold scores"), foldsFor(board, runs, colors),
    h("h2", {}, "Training curves"), curvesFor(runs, colors),
    h("h2", {}, "Feature importance"), importanceFor(runs, colors),
  ];
}
function settingsSection(runs, columns, head) {
  const maps = runs.map(settings);
  const keys = [...new Set(maps.flatMap((m) => [...m.keys()]))];
  const changed = differing(runs);
  const tasks = runs.map((run) => words(run.record.task)), places = runs.map((run) => run.record.backend);
  const row = (label, values, note) => h("tr", { class: values.every((v) => same(v, values[0])) ? "same" : null }, h("th", { scope: "row" }, label, note ? h("span", { class: "minor" }, ` ${note}`) : null),
    values.map((value) => {
      const differs = !same(value, values[0]);
      return h("td", { class: "num" }, h("span", { class: differs ? "changed" : null }, valueText(value)),
        differs ? (listChange(value, values[0]) || []).map((text) => h("small", {}, text)) : null);
    }));
  const holder = h("div", {});
  const draw = (all) => {
    const shown = all ? keys : changed;
    const extra = [["task", tasks], ["ran on", places]].filter(([, v]) => all || !v.every((x) => x === v[0]));
    let group = null;
    const body = shown.flatMap((key) => {
      const rows = maps.map((m) => m.get(key)), one = rows.find(Boolean), out = [];
      if (one.group !== group) { group = one.group; out.push(h("tr", { class: "group" }, h("th", { colspan: runs.length + 1 }, group))); }
      out.push(row(words(one.name), rows.map((r) => (r ? r.value : undefined)), rows.every((r) => !r || !r.used) ? "(not used by this model)" : null));
      return out;
    });
    if (extra.length) body.push(h("tr", { class: "group" }, h("th", { colspan: runs.length + 1 }, "How it ran")), ...extra.map(([label, values]) => row(label, values)));
    holder.replaceChildren(
      changed.length ? h("p", { class: "sub" }, `${plural(changed.length, "setting")} of ${keys.length} differ${changed.length === 1 ? "s" : ""}.`) : h("p", { class: "sub" }, `All ${keys.length} settings are the same.`),
      body.length ? columns(head(false), h("tbody", {}, body)) : "",
      h("p", { style: { "margin-top": "12px" } }, h("button", { type: "button", class: "link", onclick: () => draw(!all) }, all ? "Show only the differences" : `Show all ${keys.length} settings`)));
  };
  draw(false);
  return holder;
}

/* Run view */
function runView(board, run) {
  document.title = `${run.label}, ${board.title}`;
  const r = run.record, best = run.place === 1 ? null : board.runs.find((other) => other.place === 1);
  const metrics = Object.keys(r.metrics), splits = ["test", "validation"].filter((x) => metrics.some((k) => k.startsWith(x + "/")));
  const names = [...new Set(metrics.map((k) => k.split("/").slice(1).join("/")))].sort((a, b) => (b === board.metric) - (a === board.metric) || a.localeCompare(b));
  const facts = [
    ["Started", when(r.started_at)], ["Took", took(r.duration_seconds)], ["Status", r.status], ["Ran on", r.backend], ["Run by", [r.agent, r.actor].filter(Boolean).join(", ")],
    ["Seed", r.seed], ["Cost", r.cost], ["Experiment", r.experiment_label || r.experiment_id], ["Git revision", r.git_revision], ["Run ID", run.id],
  ].filter(([, v]) => v !== null && v !== undefined && v !== "");
  const trial = chapterOf(board, run), output = taskOutput(board, run), mates = trial ? trial.run_ids.filter((id) => id !== run.id).map((id) => RUNS.get(id)) : [];
  const source = RUNS.get(r.source_run_id);
  let group = null;
  return [
    h("nav", { class: "path", "aria-label": "Where this run belongs" }, h("a", { href: url(board) }, "Leaderboard"), h("a", { href: url(board) }, modelOf(board).name), h("span", {}, run.label)),
    h("h1", {}, run.label),
    h("p", { class: "sub" }, run.rank !== null ? `Number ${run.place} of ${board.runs.filter((x) => x.rank !== null).length} on ${board.title}. ${fitted(run)}.` : `Not ranked. ${reason(run)}.`,
      best && r.headline ? [" ", h("a", { href: compareUrl(board, [best.id, run.id]) }, `Compare with ${best.label}, the best run`), "."] : null),
    names.length ? h("dl", { class: "marks" }, names.map((name) => {
      const v = r.metrics[`test/${name}`], ranked = board.runs.filter((x) => x.rank !== null), top = bestOf(board, ranked, name);
      const gap = change(board, name, v, top), held = r.metrics[`validation/${name}`], wins = run.rank !== null && finite(v) && finite(top) && near(v, top);
      return finite(v) ? h("div", { class: wins ? "best" : null }, h("dt", {}, metricName(name)), h("dd", { class: "num" }, fmt(v)),
        h("dd", { class: "sub small" }, [run.rank === null || !gap ? null : wins ? "Best on this leaderboard" : `${gap.text} than the best`, finite(held) ? `validation ${fmt(held)}` : null].filter(Boolean).map((t, i) => (i ? t : first(t))).join(", "))) : null;
    })) : null,
    output && names.length ? h("p", { class: "sub small under" }, `The scores above are on the test rows, for the chosen one only.`) : null,
    source ? h("p", { class: "note" }, "Scores the model that was saved by ", h("a", { href: url(source.board, "run", source.id) }, source.label), ".") : null,
    output ? [h("h2", {}, `${first(words(r.task))} result`), output] : null,
    trial ? h("section", { class: "asked" }, h("p", { class: "sub small" }, trialLink(board, trial, `Experiment ${trial.number}`)), h("p", { class: "ask" }, r.hypothesis || question(trial)), conclusion(board, trial),
      mates.length ? h("p", { class: "sub" }, "Other runs in this experiment: ", mates.flatMap((other, i) => [i ? ", " : "", h("a", { href: url(board, "run", other.id) }, other.label)]), ".") : null) : null,
    cautions(board, [run]),
    run.missing.length ? h("p", { class: "note" }, `Could not read from W&B: ${run.missing.join(", ")}. Build the page again to retry.`) : null,
    h("dl", { class: "facts" }, facts.map(([label, value]) => h("div", {}, h("dt", {}, label), h("dd", {}, String(value))))),
    h("h2", {}, run.findings.length > 1 ? "Findings" : "Finding"), run.findings.length ? run.findings.map((item) => finding(item)) : h("p", { class: "sub" }, "No finding has been written yet."),
    h("h2", {}, "Scores"),
    names.length ? h("div", { class: "scroll" }, h("table", { class: "plain-table num" }, h("thead", {}, h("tr", {}, h("th", {}, "Metric"), splits.map((x) => h("th", {}, `${x} rows`)))),
      h("tbody", {}, names.map((name) => h("tr", {}, h("td", {}, metricName(name)), splits.map((x) => h("td", {}, finite(r.metrics[`${x}/${name}`]) ? fmt(r.metrics[`${x}/${name}`]) : ""))))))) : h("p", { class: "sub" }, "This run has no saved scores."),
    board.segments && run.rank !== null ? [h("h2", {}, "Scores by segment"), runSegments(board, run)] : null,
    chosenFolds(run).length > 1 || (run.folds.length && !output) ? [h("h2", {}, "Fold scores"), foldsFor(board, [run], [color(0)])] : null,
    h("h2", {}, "Training curves"), curvesFor([run], [color(0)]),
    h("h2", {}, "Feature importance"), importanceFor([run], [color(0)]),
    h("h2", {}, "Settings"),
    run.settings.length ? h("table", { class: "columns", style: { "--n": 1 } }, h("colgroup", {}, h("col"), h("col")), h("tbody", {}, run.settings.flatMap((row) => {
      const out = [];
      if (row.group !== group) { group = row.group; out.push(h("tr", { class: "group" }, h("th", { colspan: 2 }, group))); }
      const long = Array.isArray(row.value) && row.value.length > 3;
      out.push(h("tr", { class: row.used ? null : "same" }, h("th", { scope: "row" }, words(row.name), row.used ? null : h("span", { class: "minor" }, " (not used by this model)")),
        h("td", {}, long ? h("details", { style: { margin: 0 } }, h("summary", {}, valueText(row.value)), row.value.map(String).join(", ")) : valueText(row.value))));
      return out;
    }))) : h("p", { class: "sub" }, "No settings were saved."),
    h("h2", {}, "Saved record"),
    h("details", {}, h("summary", {}, run.state === "verified" ? "Show the verified record and its fingerprints" : "Show what W&B has so far"), h("pre", {}, JSON.stringify(r, null, 2))),
  ];
}

/* One experiment on its own page */
function trialView(board, trial) {
  document.title = `${question(trial)} ${board.title}`;
  return [h("nav", { class: "path", "aria-label": "Where this experiment belongs" }, h("a", { href: url(board, "experiments") }, "Experiments"), h("a", { href: url(board, "experiments") }, modelOf(board).name), h("span", {}, `Experiment ${trial.number}`)), chapter(board, trial)];
}

/* Light, dark or as the system. The choice is kept in this browser. */
const saved = () => { try { return localStorage.getItem("theme"); } catch { return null; } };
function setTheme(value) {
  if (value) document.documentElement.dataset.theme = value; else delete document.documentElement.dataset.theme;
  try { value ? localStorage.setItem("theme", value) : localStorage.removeItem("theme"); } catch { /* A private window keeps no choice. */ }
}
setTheme(saved());
const isDark = () => (document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark";

/* Address: #board, #board/experiments, #board/logbook, #/logbook, #board/experiment/N, #board/run/ID or #board/compare/ID,ID */
const PAGES = [["", "Leaderboard"], ["experiments", "Experiments"], ["logbook", "Logbook"]];
/* Moving between pages keeps the model. */
function header(current, board) {
  const switcher = h("div", {});
  const draw = () => switcher.replaceChildren(choices("Theme", [["light", "Light"], ["dark", "Dark"]], isDark() ? "dark" : "light", (value) => { setTheme(value); draw(); }));
  draw();
  document.querySelector(".top").replaceChildren(h("div", {},
    h("span", { class: "source" }, DATA.source.split("/").pop()),
    h("nav", { "aria-label": "Pages" }, board ? PAGES.map(([key, name]) => h("a", { href: url(modelOf(board).boards[0], ...(key ? [key] : [])), "aria-current": current === key ? "page" : null }, name)) : null),
    h("span", { class: "read" }, `Updated ${when(DATA.read_at)}`), switcher));
}
function route() {
  const [id, view, arg] = location.hash.slice(1).split("/").map(decodeURIComponent);
  const board = BOARDS.find((b) => b.id === id) || (MODELS[0] && MODELS[0].boards[0]);
  const main = document.querySelector("main");
  hideTip();
  if (id === "" && view === "logbook" && board) {
    header("logbook", board);
    main.replaceChildren(...logbookView(null).flat(3).filter(Boolean));
    tray(null);
    return;
  }
  if (!board) {
    header(null, null);
    tray(null);
    main.replaceChildren(h("h1", {}, "No runs yet"), h("p", { class: "sub" }, `${DATA.source} has no runs from this library. Train a model with tracking on, then build this page again.`));
    return;
  }
  const own = (key) => { const run = RUNS.get(key); return run && run.board === board ? run : null; };
  const chosen = view === "compare" ? [...new Set((arg || "").split(","))].map(own).filter(Boolean).slice(0, LIMIT) : [];
  const single = view === "run" ? own(arg) : null;
  [...picked].filter((key) => !own(key)).forEach((key) => picked.delete(key));
  const trial = view === "experiment" ? chapters(board).find((t) => String(t.number) === arg) : null;
  const model = modelOf(board), page = view === "experiments" ? trialsView(model) : view === "logbook" ? logbookView(model) : null;
  const nodes = page || (trial ? trialView(board, trial) : single ? runView(board, single) : chosen.length > 1 ? compareView(board, chosen) : boardView(board));
  header(page ? view : trial ? "experiments" : "", board);
  main.replaceChildren(...nodes.flat(3).filter(Boolean));
  tray(page || trial || single || chosen.length > 1 ? null : board);
}
addEventListener("hashchange", () => { route(); scrollTo(0, 0); document.querySelector("main").focus({ preventScroll: true }); });
route();
