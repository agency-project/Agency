// What the plugins view shows and sends, as plain functions with no page in them.
export const SCOPES = [
  ['agent', 'This run and later runs'],
  ['run', 'This run only'],
];
export const LOG_COLUMNS = ['Time', 'Plugin', 'Action', 'Inject location', 'Event', 'Effect', 'Time taken'];
export const NOT_RECORDED = '—';
export const EFFECT_COLUMN = LOG_COLUMNS.indexOf('Effect');
export const CONTROL_SERVER_LABELS = {
  available: 'Plugin control server reachable',
  not_enabled: 'Plugin control server not enabled',
  stopped: 'Plugin control server stopped',
  untrusted: 'Plugin control server not trusted',
  unreachable: 'Plugin control server not answering',
  refused: 'Plugin control server refused the request',
};

export const canControl = agentState => agentState?.control_server?.state === 'available';

export function controlServerNotice(agentState) {
  const server = agentState?.control_server;
  if (!server || server.state === 'available') return null;
  return {
    state: server.state,
    title: CONTROL_SERVER_LABELS[server.state] ?? 'Plugin control server unavailable',
    message: server.message || '',
  };
}

// One row per available plugin, plus the instances on that no available plugin explains.
export function pluginRows(agentState) {
  const control = canControl(agentState);
  const rows = (agentState?.available ?? []).map(plugin => ({
    kind: 'available',
    key: plugin.reference,
    name: plugin.name,
    displayName: plugin.display_name || plugin.name,
    summary: plugin.summary || '',
    options: plugin.options ?? [],
    enabled: Boolean(plugin.enabled),
    inRun: Boolean(plugin.enabled_in_run),
    inConfiguration: Boolean(plugin.enabled_in_configuration),
    instances: plugin.instances ?? [],
    values: plugin.values ?? null,
    canToggle: control,
  }));
  const explained = new Set(rows.flatMap(row => row.instances));
  const others = [...new Set([...(agentState?.active ?? []), ...(agentState?.configured ?? [])])]
    .filter(name => !explained.has(name))
    .map(name => ({
      kind: 'other',
      key: name,
      name,
      displayName: name,
      summary: 'Not one of the plugins in the plugins directory.',
      options: [],
      enabled: true,
      inRun: (agentState.active ?? []).includes(name),
      inConfiguration: (agentState.configured ?? []).includes(name),
      instances: [name],
      canToggle: control,
    }));
  return [...rows, ...others];
}

export function whereOn(row) {
  if (row.inRun && row.inConfiguration) return 'In the running run and in the agent configuration';
  if (row.inRun) return 'In the running run only';
  if (row.inConfiguration) return 'In the agent configuration, for the next run';
  return 'Off';
}

// The control that edits an option: a switch for a boolean, else a box for its value.
export function optionKind(option) {
  if (option.choices?.length) return 'choice';
  const type = String(option.annotation).replace(/\s*\|\s*None$/, '');
  if (type === 'bool') return 'toggle';
  if (type === 'int' || type === 'float') return 'number';
  return type === 'str' ? 'text' : 'json';
}

// The value an option has: the running plugin's, else the default when it is a literal.
export function optionValue(row, option) {
  if (row.values && option.name in row.values) return row.values[option.name];
  return option.has_default && !option.default_is_expression ? option.default : null;
}

export function optionText(option, value) {
  if (value === null || value === undefined) return '';
  return optionKind(option) === 'json' ? JSON.stringify(value) : String(value);
}

// What a control holds, as the option's value.
export function parseOption(option, raw) {
  const kind = optionKind(option);
  if (kind === 'toggle') return {ok: true, value: Boolean(raw)};
  if (kind === 'choice') {
    const found = option.choices.filter(choice => String(choice) === String(raw));
    return found.length ? {ok: true, value: found[0]} : {ok: false, error: `${option.name} has no choice ${raw}.`};
  }
  const optional = /\|\s*None$/.test(option.annotation);
  if (optional && !String(raw).trim()) return {ok: true, value: null};
  if (kind === 'text') return {ok: true, value: String(raw)};
  if (kind === 'number') {
    const value = Number(raw);
    const whole = String(option.annotation).startsWith('int');
    if (!String(raw).trim() || !Number.isFinite(value) || (whole && !Number.isInteger(value))) {
      return {ok: false, error: `${option.name} must be ${whole ? 'a whole number' : 'a number'}.`};
    }
    return {ok: true, value};
  }
  try {
    return {ok: true, value: JSON.parse(raw)};
  } catch (error) {
    return {ok: false, error: `${option.name} is not valid JSON: ${error.message}`};
  }
}

// The options a page's edits give, or the first edit that cannot be read.
export function editedOptions(options, edits = {}) {
  const value = {};
  for (const option of options) {
    if (!(option.name in edits)) continue;
    const parsed = parseOption(option, edits[option.name]);
    if (!parsed.ok) return parsed;
    value[option.name] = parsed.value;
  }
  return {ok: true, value};
}

const scopeOf = scope => (scope === 'run' ? 'run' : 'agent');
export const addBody = (plugin, options, scope) => ({plugin, options, scope: scopeOf(scope)});
export const replaceBody = (instanceName, plugin, options, scope) => ({
  instance_name: instanceName, plugin, options, scope: scopeOf(scope), withdraw_patches: false,
});
export const removeBody = (instanceName, scope, withdrawPatches = false) => ({
  instance_name: instanceName,
  scope: scopeOf(scope),
  withdraw_patches: Boolean(withdrawPatches),
});

// The handler a row names, without the plugin's name in front of it.
function handlerOf(who) {
  if (typeof who !== 'string' || !who) return null;
  const dot = who.lastIndexOf('.');
  return dot >= 0 ? who.slice(dot + 1) : who;
}

// What the plugin did in a row: the handler that ran or failed. Rows about adding, removing or
// replacing a plugin run no handler.
export function logAction(entry) {
  const payload = entry.payload ?? {};
  if (entry.type === 'plugin_applied') return handlerOf(payload.handler) ?? NOT_RECORDED;
  if (entry.type === 'plugin_error') return handlerOf(payload.plugin) ?? NOT_RECORDED;
  return NOT_RECORDED;
}

// Where in the run the plugin acted: the hook point it ran at.
export function logInjectLocation(entry) {
  const point = entry.payload?.point;
  return typeof point === 'string' && point ? point : NOT_RECORDED;
}

export function formatDuration(seconds) {
  if (!Number.isFinite(seconds)) return NOT_RECORDED;
  return seconds < 1 ? `${(seconds * 1000).toFixed(1)} ms` : `${seconds.toFixed(2)} s`;
}

export const logTimeTaken = entry => formatDuration(entry.payload?.duration_s);

// The name shown for a plugin instance: its public name when its type gives one, else the instance name.
export const pluginLabel = (instanceName, displayNames) => displayNames?.[instanceName] || instanceName;

// The cells of a row, in the order of LOG_COLUMNS.
export function logCells(entry, displayNames = {}) {
  return [
    formatClock(entry.timestamp), pluginLabel(entry.plugin, displayNames) ?? NOT_RECORDED, logAction(entry),
    logInjectLocation(entry), entry.type, logEffect(entry), logTimeTaken(entry),
  ];
}

// The fields of a row worth a reader's time that no column carries.
export function logDetails(entry) {
  const payload = entry.payload ?? {};
  const shown = {details: payload.details, trigger: payload.trigger};
  return Object.fromEntries(Object.entries(shown).filter(([, value]) => value !== undefined && value !== null));
}

export const logDiffs = entry => (Array.isArray(entry.diffs) ? entry.diffs : []);

// One diff per step of an edit made in steps, in the order the steps ran.
export const logStepDiffs = entry => (Array.isArray(entry.step_diffs) ? entry.step_diffs : []);

// The ids of the rows with a diff whose blocks the data log does not hold yet.
export const pendingLogIds = entries => entries
  .filter(entry => logDiffs(entry).some(diff => diff.pending))
  .map(entry => entry.id);

// What a row did, as pieces of text: the tools a model response called and whether they were
// batched, or the lines a context edit added and removed. A piece of kind 'added' or 'removed' is
// drawn green or red.
export function logEffectSegments(entry) {
  const details = entry.payload?.details ?? {};
  if (Array.isArray(details.tools) && details.tools.length) {
    const count = details.tools.length;
    return [{text: `${count} ${count === 1 ? 'call' : 'calls'}, ${details.batched ? 'batched' : 'not batched'}: ${details.tools.join(', ')}`}];
  }
  const diffs = logDiffs(entry).filter(diff => !diff.unavailable);
  if (!diffs.length) return [{text: NOT_RECORDED}];
  const total = key => diffs.reduce((sum, diff) => sum + (diff[key] ?? 0), 0);
  const patches = entry.payload?.patch_count;
  const sent = logDiffs(entry).length;
  const partial = Number.isFinite(patches) && patches > sent ? ` (first ${sent} of ${patches} patches)` : '';
  return [
    {text: `+${total('added')}`, kind: 'added'}, {text: ' '}, {text: `-${total('removed')}`, kind: 'removed'},
    {text: ` lines${partial}`},
  ];
}

export const logEffect = entry => logEffectSegments(entry).map(part => part.text).join('');

export function formatTimestamp(seconds) {
  return Number.isFinite(seconds) ? new Date(seconds * 1000).toISOString().replace('T', ' ').replace('Z', ' UTC') : '';
}

const two = value => String(value).padStart(2, '0');

// The clock time of a row in the reader's time zone; the full date is in the row's tooltip.
export function formatClock(seconds) {
  if (!Number.isFinite(seconds)) return '';
  const moment = new Date(seconds * 1000);
  return `${two(moment.getHours())}:${two(moment.getMinutes())}:${two(moment.getSeconds())}.${String(moment.getMilliseconds()).padStart(3, '0')}`;
}

export function agentOption(agent) {
  const server = {available: 'control server on', not_enabled: 'no control server'}[agent.control_server]
    ?? 'control server unavailable';
  return `${agent.agname} — ${server}`;
}
