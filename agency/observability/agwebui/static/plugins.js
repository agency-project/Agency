import {escapeHTML as esc} from './event-details.js';
import {
  EFFECT_COLUMN, LOG_COLUMNS, SCOPES, addBody, agentOption, canControl, controlServerNotice, editedOptions, formatTimestamp,
  logCells, logDetails, logDiffs, logEffectSegments, logStepDiffs, optionKind, optionText, optionValue, parseOption,
  pendingLogIds, pluginLabel, pluginRows, removeBody, replaceBody, whereOn,
} from './plugins-model.js';

const $ = id => document.getElementById(id);
const VIEWS = ['Plugins', 'Logs'];
const params = new URLSearchParams(location.search);
const state = {
  agents: [], agname: params.get('agent') || '', view: VIEWS.includes(params.get('view')) ? params.get('view') : 'Plugins',
  scope: 'agent', agentState: null, rows: [], edits: {}, openPlugins: new Set(), rowErrors: {}, busy: false,
  logs: {entries: [], next_before: null, plugins: [], display_names: {}}, logPlugin: params.get('plugin') || '', loaded: false,
  openLogs: new Set(), arrivedLogs: new Set(), pendingRounds: new Map(),
};
let generation = 0;
let logGeneration = 0;
// How often the shown log asks for rows newer than the newest one it has.
const LIVE_REFRESH_MS = 1500;
// A row whose diff waits for blocks that the data log stores when a model response ends is asked
// for again each round, for at most this many rounds and this many rows per round.
const MAXIMUM_PENDING_ROUNDS = 400;
const PENDING_ROWS_PER_ROUND = 50;
let liveRefreshBusy = false;

const agentURL = suffix => `/api/plugins/agents/${encodeURIComponent(state.agname)}${suffix}`;
async function request(url, init) {
  const response = await fetch(url, init);
  let data = null;
  try {
    data = await response.json();
  } catch (error) {
    data = null;
  }
  return {ok: response.ok, status: response.status, data};
}
const post = (suffix, body) => request(agentURL(suffix), {
  method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
});
const failure = result => result.data?.error || result.data?.detail?.[0]?.msg || `The request failed (${result.status}).`;
const setStatus = text => {$('plugins-status').textContent = text;};

function updateURL() {
  const url = new URL(location.href);
  const set = (key, value) => value ? url.searchParams.set(key, value) : url.searchParams.delete(key);
  set('agent', state.agname);
  set('view', state.view);
  set('plugin', state.view === 'Logs' ? state.logPlugin : '');
  history.replaceState(null, '', url);
}

function renderChrome() {
  $('plugins-agent').innerHTML = '<option value="">Select an agent</option>' + state.agents.map(agent =>
    `<option value="${esc(agent.agname)}"${agent.agname === state.agname ? ' selected' : ''}>${esc(agentOption(agent))}</option>`).join('');
  $('plugins-scope').innerHTML = SCOPES.map(([value, label]) =>
    `<option value="${value}"${value === state.scope ? ' selected' : ''}>${esc(label)}</option>`).join('');
  $('plugins-views').innerHTML = VIEWS.map(view =>
    `<button data-view="${esc(view)}" class="${view === state.view ? 'active' : ''}" aria-current="${view === state.view ? 'page' : 'false'}">${esc(view)}</button>`).join('');
  const notice = controlServerNotice(state.agentState);
  const host = $('plugins-notice');
  host.hidden = !notice;
  host.classList.toggle('error', Boolean(notice) && notice.state !== 'not_enabled');
  host.innerHTML = notice ? `<strong>${esc(notice.title)}</strong>${esc(notice.message)}` : '';
}

function optionControl(row, index, option) {
  // A running plugin's options can be changed only when its agent reports their values.
  const locked = row.enabled && (!row.values || !row.canToggle);
  const disabled = locked || state.busy ? ' disabled' : '';
  const edit = row.enabled ? undefined : state.edits[row.key]?.[option.name];
  const value = edit === undefined ? optionValue(row, option) : edit;
  const kind = optionKind(option);
  const target = `data-card="${index}" data-option="${esc(option.name)}"`;
  const label = `aria-label="${esc(option.name)} of ${esc(row.displayName)}"`;
  if (kind === 'toggle') {
    return `<button class="option-switch" role="switch" aria-checked="${Boolean(value)}" ${target} ${label}${disabled}>${value ? 'On' : 'Off'}</button>`;
  }
  const text = edit === undefined ? optionText(option, value) : String(edit);
  if (kind === 'choice') {
    const choices = option.choices.map(choice => `<option value="${esc(choice)}"${String(choice) === text ? ' selected' : ''}>${esc(choice)}</option>`);
    return `<select ${target} ${label}${disabled}>${choices.join('')}</select>`;
  }
  const hint = option.default_is_expression ? ` placeholder="default: ${esc(option.default)}"` : '';
  if (text.includes('\n') || text.length > 60) {
    return `<textarea ${target} ${label} rows="5" spellcheck="false"${hint}${disabled}>${esc(text)}</textarea>`;
  }
  return `<input type="text" ${kind === 'number' ? 'inputmode="decimal" ' : ''}${target} ${label} value="${esc(text)}" spellcheck="false"${hint}${disabled}>`;
}

function configMarkup(row, index) {
  if (row.kind !== 'available' || !row.options.length) {
    return '<div class="plugin-config"><p>This plugin has no options.</p></div>';
  }
  const note = row.enabled && !row.values
    ? '<p>Restart the agent session to change the options of this running plugin.</p>' : '';
  const fields = row.options.map(option => `<div class="plugin-field">
    <div class="plugin-field-name"><strong>${esc(option.name)}</strong><span>${esc(option.description || '')}</span></div>
    ${optionControl(row, index, option)}</div>`).join('');
  return `<div class="plugin-config">${note}${fields}</div>`;
}

function pluginsMarkup() {
  if (!state.rows.length) {
    return '<p class="plugins-empty">No plugins were found in the plugins directory.</p>';
  }
  return `<ul class="plugin-list">${state.rows.map((row, index) => {
    const disabled = !row.canToggle || state.busy;
    const error = state.rowErrors[row.key];
    const open = state.openPlugins.has(row.key);
    return `<li class="plugin-card ${row.enabled ? 'on' : 'off'}" data-card="${index}">
      <h3><button class="plugin-expand" aria-expanded="${open}" data-card="${index}">${esc(row.displayName)}</button></h3>
      <button class="plugin-switch" role="switch" aria-checked="${row.enabled}" data-index="${index}"${disabled ? ' disabled' : ''}
        aria-label="${esc(row.displayName)} ${row.enabled ? 'is on; turn it off' : 'is off; turn it on'}">${row.enabled ? 'On' : 'Off'}</button>
      <div class="plugin-summary">${esc(row.summary)}</div>
      <div class="plugin-where">${esc(whereOn(row))}</div>
      ${open ? configMarkup(row, index) : ''}
      ${error ? `<div class="plugin-error" role="alert">${esc(error)}</div>` : ''}
    </li>`;
  }).join('')}</ul>`;
}

const openAttribute = key => (state.openLogs.has(key) ? ' open' : '');

function markedText(text, marks) {
  if (!marks?.length) return esc(text);
  let html = '';
  let at = 0;
  for (const [start, end] of marks) {
    html += `${esc(text.slice(at, start))}<mark>${esc(text.slice(start, end))}</mark>`;
    at = end;
  }
  return html + esc(text.slice(at));
}

const SIGNS = {add: '+', remove: '-', context: ''};

function diffLineMarkup(line) {
  return `<tr class="diff-line ${esc(line.kind)}"><td class="diff-number">${esc(line.old ?? '')}</td>`
    + `<td class="diff-number">${esc(line.new ?? '')}</td><td class="diff-sign">${SIGNS[line.kind] ?? ''}</td>`
    + `<td class="diff-code">${markedText(line.text, line.marks) || '&nbsp;'}</td></tr>`;
}

// A diff is folded until the reader opens it.
function diffMarkup(diff, heading, foldKey) {
  const title = heading ? esc(heading) : [diff.block_type, diff.role].filter(Boolean).map(esc).join(' · ') || 'Block';
  const stats = diff.unavailable ? '' : `<span class="diff-stat"><b class="added">+${esc(diff.added ?? 0)}</b> <b class="removed">-${esc(diff.removed ?? 0)}</b></span>`;
  let body;
  if (diff.unavailable) body = `<p class="diff-note">${esc(diff.unavailable)}</p>`;
  else if (diff.unchanged) body = '<p class="diff-note">The text of this block is unchanged.</p>';
  else {
    const hunks = diff.hunks.map(hunk => `<tr class="diff-hunk"><td colspan="4">${esc(hunk.header)}</td></tr>${hunk.lines.map(diffLineMarkup).join('')}`).join('');
    body = `<table class="diff-table"><colgroup><col class="diff-number-column"><col class="diff-number-column"><col class="diff-sign-column"><col></colgroup><tbody>${hunks}</tbody></table>`;
  }
  const head = `<span>${title}</span>${stats}`;
  return `<details class="diff" data-log="${esc(foldKey)}"${openAttribute(foldKey)}><summary class="diff-head">${head}</summary>${body}</details>`;
}

function logDetailMarkup(entry) {
  const details = logDetails(entry);
  const facts = Object.keys(details).length ? `<pre>${esc(JSON.stringify(details, null, 2))}</pre>` : '';
  const steps = logStepDiffs(entry);
  const stepDiffs = steps.map((diff, index) => diffMarkup(diff, `Step ${index + 1}: ${diff.name}`, `${entry.id}:step:${index}`)).join('');
  const whole = steps.length ? 'All steps together' : '';
  const diffs = stepDiffs + logDiffs(entry).map((diff, index) => diffMarkup(diff, whole, `${entry.id}:diff:${index}`)).join('');
  const record = `<details data-log="${esc(entry.id)}:record"${openAttribute(`${entry.id}:record`)}><summary>Whole record</summary><pre>${esc(JSON.stringify(entry.payload, null, 2))}</pre></details>`;
  return `<tr class="log-detail"><td colspan="${LOG_COLUMNS.length}"><div class="log-body">${facts}${diffs}${record}</div></td></tr>`;
}

const effectMarkup = entry => logEffectSegments(entry)
  .map(part => (part.kind ? `<b class="${part.kind}">${esc(part.text)}</b>` : esc(part.text))).join('');

function logEntryMarkup(entry) {
  const opened = state.openLogs.has(entry.id);
  const classes = `log-row${entry.type === 'plugin_error' ? ' error' : ''}${state.arrivedLogs.has(entry.id) ? ' arrived' : ''}`;
  const cells = logCells(entry, state.logs.display_names);
  const first = `<button class="log-toggle" aria-expanded="${opened}" aria-label="${opened ? 'Hide' : 'Show'} what this entry did">${opened ? '▾' : '▸'}</button>${esc(cells[0])}`;
  const row = `<tr class="${classes}" data-log-row="${esc(entry.id)}"><td title="${esc(formatTimestamp(entry.timestamp))}">${first}</td>`
    + cells.slice(1).map((cell, position) => `<td title="${esc(cell)}">${position + 1 === EFFECT_COLUMN ? effectMarkup(entry) : esc(cell)}</td>`).join('') + '</tr>';
  return row + (opened ? logDetailMarkup(entry) : '');
}

function logsMarkup() {
  const displayNames = state.logs.display_names;
  const names = [...new Set([...state.logs.plugins, ...(state.logPlugin ? [state.logPlugin] : [])])]
    .sort((a, b) => pluginLabel(a, displayNames).localeCompare(pluginLabel(b, displayNames)));
  const filter = `<div class="log-toolbar"><label>Plugin<select id="log-plugin"><option value="">All plugins</option>${names.map(name =>
    `<option value="${esc(name)}"${name === state.logPlugin ? ' selected' : ''}>${esc(pluginLabel(name, displayNames))}</option>`).join('')}</select></label></div>`;
  const entries = state.logs.entries;
  const table = entries.length
    ? `<table class="log-table"><thead><tr>${LOG_COLUMNS.map(name => `<th scope="col">${esc(name)}</th>`).join('')}</tr></thead><tbody>${entries.map(logEntryMarkup).join('')}</tbody></table>`
    : '<p class="plugins-empty">No plugin activity is recorded for this selection.</p>';
  const pager = `<div class="log-pager"><span>${entries.length} shown, newest first, updating live</span>${state.logs.next_before ? '<button id="log-older">Older</button>' : ''}</div>`;
  return filter + table + pager;
}

function render() {
  renderChrome();
  const content = $('plugins-content');
  if (!state.agents.length && state.loaded) {
    content.innerHTML = '<p class="plugins-empty">No agents are registered in this log directory yet.</p>';
  } else if (!state.agname) {
    content.innerHTML = '<p class="plugins-empty">Select an agent to see its plugins.</p>';
  } else if (!state.agentState) {
    content.innerHTML = '<p class="loading-state">Reading plugins…</p>';
  } else {
    content.innerHTML = state.view === 'Plugins' ? pluginsMarkup() : logsMarkup();
  }
}

async function loadLogs({older = false, onlyIfChanged = false} = {}) {
  if (!state.agname) return;
  const mine = older ? logGeneration : ++logGeneration;
  const query = new URLSearchParams({limit: '50'});
  if (state.logPlugin) query.set('plugin', state.logPlugin);
  if (older && state.logs.next_before) query.set('before', state.logs.next_before);
  const result = await request(agentURL(`/logs?${query}`));
  if (mine !== logGeneration) return;
  if (!result.ok) {
    setStatus(failure(result));
    return;
  }
  const unchanged = !result.data.entries.length && !state.logs.entries.length
    && result.data.plugins.join('\n') === state.logs.plugins.join('\n');
  if (onlyIfChanged && unchanged) return;
  state.logs = older
    ? {...result.data, entries: [...state.logs.entries, ...result.data.entries]}
    : result.data;
  // The Plugins view shows nothing of the log, and drawing it again would close what the reader opened.
  if (state.view === 'Logs') render();
}

function newestLogParameters() {
  const query = new URLSearchParams({limit: '50', after: state.logs.entries[0].id});
  if (state.logPlugin) query.set('plugin', state.logPlugin);
  return query;
}

// Puts the rows newer than the newest shown row first. Answers whether the shown log changed.
async function bringInNewLogs(mine) {
  const result = await request(agentURL(`/logs?${newestLogParameters()}`));
  if (mine !== logGeneration || !result.ok) return false;
  if (result.data.next_before) {
    await loadLogs();
    return false;
  }
  const shown = new Set(state.logs.entries.map(entry => entry.id));
  const fresh = result.data.entries.filter(entry => !shown.has(entry.id));
  const namesChanged = result.data.plugins.join('\n') !== state.logs.plugins.join('\n');
  if (!fresh.length && !namesChanged) return false;
  state.arrivedLogs = new Set(fresh.map(entry => entry.id));
  state.logs = {
    ...state.logs, entries: [...fresh, ...state.logs.entries], plugins: result.data.plugins,
    display_names: result.data.display_names ?? state.logs.display_names,
  };
  return true;
}

// Reads again the shown rows whose diffs wait for blocks and swaps in the rows that changed.
// Answers whether the shown log changed.
async function refetchPendingLogs(mine) {
  const ids = pendingLogIds(state.logs.entries)
    .filter(id => (state.pendingRounds.get(id) ?? 0) < MAXIMUM_PENDING_ROUNDS)
    .slice(0, PENDING_ROWS_PER_ROUND);
  if (!ids.length || mine !== logGeneration) return false;
  for (const id of ids) state.pendingRounds.set(id, (state.pendingRounds.get(id) ?? 0) + 1);
  const result = await request(agentURL(`/logs?${new URLSearchParams({ids: ids.join(',')})}`));
  if (mine !== logGeneration || !result.ok) return false;
  const answered = new Map(result.data.entries.map(entry => [entry.id, entry]));
  let changed = false;
  const entries = state.logs.entries.map(entry => {
    const next = answered.get(entry.id);
    if (!next || JSON.stringify(next.diffs) === JSON.stringify(entry.diffs)) return entry;
    changed = true;
    return next;
  });
  if (changed) state.logs = {...state.logs, entries};
  return changed;
}

// Brings the shown log up to date without a click. Rows already shown stay as they are, except
// rows whose diffs wait for blocks, and an entry the reader has opened stays open.
async function refreshLogs() {
  if (!state.agname || !state.agentState || liveRefreshBusy || document.hidden) return;
  if (!state.logs.entries.length) {
    await loadLogs({onlyIfChanged: true});
    return;
  }
  liveRefreshBusy = true;
  const mine = logGeneration;
  try {
    const arrived = await bringInNewLogs(mine);
    const resolved = await refetchPendingLogs(mine);
    if ((arrived || resolved) && state.view === 'Logs') render();
  } finally {
    liveRefreshBusy = false;
  }
}

function scheduleLogRefresh() {
  setTimeout(async () => {
    try {
      await refreshLogs();
    } catch (error) {
      // The next round asks again.
    }
    scheduleLogRefresh();
  }, LIVE_REFRESH_MS);
}

async function loadAgent() {
  const mine = ++generation;
  ++logGeneration;
  state.agentState = null;
  state.rows = [];
  state.logs = {entries: [], next_before: null, plugins: [], display_names: {}};
  state.openLogs = new Set();
  state.arrivedLogs = new Set();
  state.pendingRounds = new Map();
  render();
  if (!state.agname) return;
  setStatus('Reading plugins…');
  const result = await request(agentURL(''));
  if (mine !== generation) return;
  if (!result.ok) {
    $('plugins-content').innerHTML = `<p class="plugins-empty" role="alert">${esc(failure(result))}</p>`;
    setStatus(failure(result));
    return;
  }
  state.agentState = result.data;
  state.rows = pluginRows(result.data);
  setStatus(canControl(result.data) ? `Plugins of ${state.agname}` : 'Plugins can be read but not changed');
  render();
  await loadLogs();
}

async function loadAgents() {
  const result = await request('/api/plugins/agents');
  if (!result.ok) {
    setStatus(failure(result));
    state.loaded = true;
    render();
    return;
  }
  state.agents = result.data.agents;
  state.loaded = true;
  if (!state.agents.some(agent => agent.agname === state.agname)) {
    const preferred = state.agents.find(agent => agent.control_server === 'available') ?? state.agents[0];
    state.agname = preferred ? preferred.agname : '';
  }
  updateURL();
  await loadAgent();
}

async function toggle(index) {
  const row = state.rows[index];
  if (!row || state.busy || !canControl(state.agentState)) return;
  delete state.rowErrors[row.key];
  let perform;
  if (row.enabled) {
    const withdraw = $('plugins-withdraw').checked;
    perform = async () => {
      for (const name of row.instances) {
        const result = await post('/remove', removeBody(name, state.scope, withdraw));
        if (!result.ok) return result;
      }
      return {ok: true};
    };
  } else {
    const parsed = editedOptions(row.options, state.edits[row.key]);
    if (!parsed.ok) {
      state.rowErrors[row.key] = parsed.error;
      render();
      return;
    }
    perform = () => post('/add', addBody(row.key, parsed.value, state.scope));
  }
  await change(row, perform, `${row.enabled ? 'Turning off' : 'Turning on'} ${row.displayName}…`,
    `${row.displayName} is now ${row.enabled ? 'off' : 'on'}`);
}

// Sends a change of a plugin, then reads the agent's plugins again.
async function change(row, perform, doing, done) {
  state.busy = true;
  render();
  setStatus(doing);
  const result = await perform();
  state.busy = false;
  if (result.ok) delete state.edits[row.key];
  else state.rowErrors[row.key] = failure(result);
  setStatus(result.ok ? done : `${row.displayName} did not change`);
  const errors = {...state.rowErrors};
  await loadAgent();
  state.rowErrors = errors;
  render();
}

// Keeps the edit of a plugin that is off for when it is turned on; a plugin that is on is replaced
// by one with the new value right away.
async function setOption(index, name, raw) {
  const row = state.rows[index];
  const option = row?.options.find(candidate => candidate.name === name);
  if (!option || state.busy) return;
  delete state.rowErrors[row.key];
  if (!row.enabled) {
    state.edits[row.key] = {...state.edits[row.key], [name]: raw};
    render();
    return;
  }
  if (!row.values || !canControl(state.agentState)) return;
  const parsed = parseOption(option, raw);
  if (!parsed.ok) {
    state.rowErrors[row.key] = parsed.error;
    render();
    return;
  }
  if (JSON.stringify(parsed.value) === JSON.stringify(optionValue(row, option))) return;
  const options = {...row.values, [name]: parsed.value};
  await change(row, () => post('/replace', replaceBody(row.instances[0], row.key, options, state.scope)),
    `Changing ${name} of ${row.displayName}…`, `${name} of ${row.displayName} changed`);
}

function toggleCard(index) {
  const key = state.rows[index]?.key;
  if (!key) return;
  if (state.openPlugins.has(key)) state.openPlugins.delete(key);
  else state.openPlugins.add(key);
  render();
}

$('plugins-content').addEventListener('click', event => {
  const switchButton = event.target.closest('.plugin-switch');
  if (switchButton) toggle(Number(switchButton.dataset.index));
  const optionSwitch = event.target.closest('.option-switch');
  if (optionSwitch) {
    setOption(Number(optionSwitch.dataset.card), optionSwitch.dataset.option, optionSwitch.getAttribute('aria-checked') !== 'true');
  }
  // A click anywhere on a plugin's card, outside its switch and its options, opens or closes it.
  const card = event.target.closest('[data-card]');
  if (card && !switchButton && !optionSwitch && !event.target.closest('.plugin-config')) toggleCard(Number(card.dataset.card));
  if (event.target.closest('#log-older')) loadLogs({older: true});
  const logRow = event.target.closest('tr[data-log-row]');
  if (logRow) {
    const key = logRow.dataset.logRow;
    if (state.openLogs.has(key)) state.openLogs.delete(key);
    else state.openLogs.add(key);
    render();
  }
});
// A toggle event does not bubble, so the page listens for it while it travels down.
$('plugins-content').addEventListener('toggle', event => {
  const key = event.target?.dataset?.log;
  if (!key) return;
  if (event.target.open) state.openLogs.add(key);
  else state.openLogs.delete(key);
}, true);
$('plugins-content').addEventListener('change', event => {
  const field = event.target.dataset;
  if (field?.option !== undefined) setOption(Number(field.card), field.option, event.target.value);
  if (event.target.id === 'log-plugin') {
    state.logPlugin = event.target.value;
    updateURL();
    state.logs = {entries: [], next_before: null, plugins: state.logs.plugins};
    state.arrivedLogs = new Set();
    loadLogs();
  }
});
$('plugins-views').addEventListener('click', event => {
  const button = event.target.closest('button[data-view]');
  if (!button) return;
  state.view = button.dataset.view;
  updateURL();
  render();
});
$('plugins-agent').addEventListener('change', event => {
  state.agname = event.target.value;
  state.rowErrors = {};
  state.edits = {};
  updateURL();
  loadAgent();
});
$('plugins-scope').addEventListener('change', event => {
  state.scope = event.target.value === 'run' ? 'run' : 'agent';
});
$('refresh').addEventListener('click', loadAgents);

render();
loadAgents();
scheduleLogRefresh();
