import {escapeHTML as esc} from './event-details.js';
import {
  SCOPES, addBody, agentOption, canControl, controlServerNotice, formatTimestamp, logDetails, logLabel,
  logPatches, logSummary, optionHint, parseOptions, pluginRows, removeBody, whereOn,
} from './plugins-model.js';

const $ = id => document.getElementById(id);
const VIEWS = ['Plugins', 'Logs'];
const params = new URLSearchParams(location.search);
const state = {
  agents: [], agname: params.get('agent') || '', view: VIEWS.includes(params.get('view')) ? params.get('view') : 'Plugins',
  scope: 'agent', agentState: null, rows: [], optionText: {}, rowErrors: {}, busy: false,
  logs: {entries: [], next_before: null, plugins: []}, logPlugin: params.get('plugin') || '', loaded: false,
};
let generation = 0;
let logGeneration = 0;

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

function optionsMarkup(row, index) {
  if (row.kind !== 'available') return '';
  const listed = row.options.length
    ? `<ul>${row.options.map(option => `<li>${esc(optionHint(option))}</li>`).join('')}</ul>`
    : '<p>This plugin has no options.</p>';
  const entry = row.enabled ? '' : `<label>Options as JSON, used when turning it on
    <textarea data-options="${index}" spellcheck="false" placeholder="{}" aria-label="Options of ${esc(row.name)}">${esc(state.optionText[row.key] ?? '')}</textarea></label>`;
  return `<details class="plugin-options"><summary>Options</summary>${listed}${entry}</details>`;
}

function pluginsMarkup() {
  if (!state.rows.length) {
    return '<p class="plugins-empty">No plugins were found in the plugins directory.</p>';
  }
  return `<ul class="plugin-list">${state.rows.map((row, index) => {
    const disabled = !row.canToggle || state.busy;
    const error = state.rowErrors[row.key];
    return `<li class="plugin-card ${row.enabled ? 'on' : 'off'}">
      <h3>${esc(row.name)}</h3>
      <button class="plugin-switch" role="switch" aria-checked="${row.enabled}" data-index="${index}"${disabled ? ' disabled' : ''}
        aria-label="${esc(row.name)} ${row.enabled ? 'is on; turn it off' : 'is off; turn it on'}">${row.enabled ? 'On' : 'Off'}</button>
      <div class="plugin-summary">${esc(row.summary)}</div>
      <div class="plugin-where">${esc(whereOn(row))}</div>
      ${optionsMarkup(row, index)}
      ${error ? `<div class="plugin-error" role="alert">${esc(error)}</div>` : ''}
    </li>`;
  }).join('')}</ul>`;
}

function patchesMarkup(entry) {
  const patches = logPatches(entry);
  if (!patches) return '';
  const omitted = patches.omitted ? ` · ${patches.omitted} more not shown` : '';
  return `<div><strong>Patches</strong> (${esc(patches.count)}${esc(omitted)})</div><pre>${esc(JSON.stringify(patches.patches, null, 2))}</pre>`;
}

function logEntryMarkup(entry) {
  const details = logDetails(entry);
  const body = Object.keys(details).length ? `<pre>${esc(JSON.stringify(details, null, 2))}</pre>` : '';
  return `<details class="log-entry ${entry.type === 'plugin_error' ? 'error' : ''}"><summary>
      <span class="log-time">${esc(formatTimestamp(entry.timestamp))}</span><span>${esc(entry.plugin ?? '')}</span>
      <span>${esc(logLabel(entry))}</span><span class="log-summary">${esc(logSummary(entry))}</span></summary>
      <div class="log-body">${body}${patchesMarkup(entry)}<details><summary>Whole record</summary><pre>${esc(JSON.stringify(entry.payload, null, 2))}</pre></details></div></details>`;
}

function logsMarkup() {
  const names = [...new Set([...state.logs.plugins, ...(state.logPlugin ? [state.logPlugin] : [])])].sort();
  const filter = `<div class="log-toolbar"><label>Plugin<select id="log-plugin"><option value="">All plugins</option>${names.map(name =>
    `<option value="${esc(name)}"${name === state.logPlugin ? ' selected' : ''}>${esc(name)}</option>`).join('')}</select></label></div>`;
  const entries = state.logs.entries;
  const rows = entries.length ? entries.map(logEntryMarkup).join('') : '<p class="plugins-empty">No plugin activity is recorded for this selection.</p>';
  const pager = `<div class="log-pager"><span>${entries.length} shown, newest first</span>${state.logs.next_before ? '<button id="log-older">Older</button>' : ''}</div>`;
  return filter + rows + pager;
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

async function loadLogs(older = false) {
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
  state.logs = older
    ? {...result.data, entries: [...state.logs.entries, ...result.data.entries]}
    : result.data;
  render();
}

async function loadAgent() {
  const mine = ++generation;
  ++logGeneration;
  state.agentState = null;
  state.rows = [];
  state.logs = {entries: [], next_before: null, plugins: []};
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
    const parsed = parseOptions(state.optionText[row.key]);
    if (!parsed.ok) {
      state.rowErrors[row.key] = parsed.error;
      render();
      return;
    }
    perform = () => post('/add', addBody(row.key, parsed.value, state.scope));
  }
  state.busy = true;
  render();
  setStatus(`${row.enabled ? 'Turning off' : 'Turning on'} ${row.name}…`);
  const result = await perform();
  state.busy = false;
  if (!result.ok) state.rowErrors[row.key] = failure(result);
  setStatus(result.ok ? `${row.name} is now ${row.enabled ? 'off' : 'on'}` : `${row.name} did not change`);
  const errors = {...state.rowErrors};
  await loadAgent();
  state.rowErrors = errors;
  render();
}

$('plugins-content').addEventListener('click', event => {
  const switchButton = event.target.closest('.plugin-switch');
  if (switchButton) toggle(Number(switchButton.dataset.index));
  if (event.target.closest('#log-older')) loadLogs(true);
});
$('plugins-content').addEventListener('input', event => {
  const area = event.target.closest('textarea[data-options]');
  if (area && state.rows[Number(area.dataset.options)]) state.optionText[state.rows[Number(area.dataset.options)].key] = area.value;
});
$('plugins-content').addEventListener('change', event => {
  if (event.target.id === 'log-plugin') {
    state.logPlugin = event.target.value;
    updateURL();
    state.logs = {entries: [], next_before: null, plugins: state.logs.plugins};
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
  updateURL();
  loadAgent();
});
$('plugins-scope').addEventListener('change', event => {
  state.scope = event.target.value === 'run' ? 'run' : 'agent';
});
$('refresh').addEventListener('click', loadAgents);

render();
loadAgents();
