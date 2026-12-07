// What the plugins view shows and sends, as plain functions with no page in them.
export const SCOPES = [
  ['agent', 'This run and later runs'],
  ['run', 'This run only'],
];
export const LOG_TYPE_LABELS = {
  plugin_applied: 'Applied',
  plugin_error: 'Error',
  plugin_added: 'Added',
  plugin_removed: 'Removed',
  plugin_replaced: 'Replaced',
};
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
    summary: plugin.summary || '',
    options: plugin.options ?? [],
    enabled: Boolean(plugin.enabled),
    inRun: Boolean(plugin.enabled_in_run),
    inConfiguration: Boolean(plugin.enabled_in_configuration),
    instances: plugin.instances ?? [],
    canToggle: control,
  }));
  const explained = new Set(rows.flatMap(row => row.instances));
  const others = [...new Set([...(agentState?.active ?? []), ...(agentState?.configured ?? [])])]
    .filter(name => !explained.has(name))
    .map(name => ({
      kind: 'other',
      key: name,
      name,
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

// Options typed as JSON: empty means none, anything else must be one JSON object.
export function parseOptions(text) {
  const trimmed = String(text ?? '').trim();
  if (!trimmed) return {ok: true, value: {}};
  let value;
  try {
    value = JSON.parse(trimmed);
  } catch (error) {
    return {ok: false, error: `Options are not valid JSON: ${error.message}`};
  }
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return {ok: false, error: 'Options must be one JSON object, such as {"level": "light"}.'};
  }
  return {ok: true, value};
}

const scopeOf = scope => (scope === 'run' ? 'run' : 'agent');
export const addBody = (plugin, options, scope) => ({plugin, options, scope: scopeOf(scope)});
export const removeBody = (instanceName, scope, withdrawPatches = false) => ({
  instance_name: instanceName,
  scope: scopeOf(scope),
  withdraw_patches: Boolean(withdrawPatches),
});

export function optionHint(option) {
  const fallback = option.default_is_expression
    ? `computed: ${option.default}`
    : option.has_default
      ? JSON.stringify(option.default)
      : 'required';
  return `${option.name} (${option.annotation}) — default ${fallback}${option.description ? ` — ${option.description}` : ''}`;
}

export function logLabel(entry) {
  return LOG_TYPE_LABELS[entry.type] ?? entry.type;
}

const text = value => (typeof value === 'string' ? value : JSON.stringify(value));

// A one-line account of a log row, from whichever fields it carries.
export function logSummary(entry) {
  const payload = entry.payload ?? {};
  switch (entry.type) {
    case 'plugin_applied': {
      const count = payload.patch_count ?? (Array.isArray(payload.patches) ? payload.patches.length : null);
      const parts = [payload.point, payload.handler].filter(Boolean);
      if (count != null) parts.push(`${count} patch${count === 1 ? '' : 'es'}`);
      if (typeof payload.duration_s === 'number') parts.push(`${payload.duration_s}s`);
      return parts.join(' · ') || 'Changed something';
    }
    case 'plugin_error':
      return [payload.point, payload.error].filter(Boolean).map(text).join(' · ') || 'Raised an error';
    case 'plugin_added':
      return ['Added to the run', payload.plugin_type, payload.position != null ? `position ${payload.position}` : null]
        .filter(Boolean).join(' · ');
    case 'plugin_removed':
      return `Removed from the run${payload.withdrawn_patches != null ? ` · ${payload.withdrawn_patches} patches withdrawn` : ''}`;
    case 'plugin_replaced':
      return ['Replaced by another plugin', payload.plugin_type].filter(Boolean).join(' · ');
    default:
      return entry.type;
  }
}

// The fields of a row worth a reader's time, apart from the ones the summary already says.
export function logDetails(entry) {
  const payload = entry.payload ?? {};
  const shown = {details: payload.details, trigger: payload.trigger};
  return Object.fromEntries(Object.entries(shown).filter(([, value]) => value !== undefined && value !== null));
}

export function logPatches(entry) {
  const payload = entry.payload ?? {};
  if (!Array.isArray(payload.patches)) return null;
  return {
    patches: payload.patches,
    omitted: Number.isFinite(payload.patches_omitted) ? payload.patches_omitted : 0,
    count: payload.patch_count ?? payload.patches.length,
  };
}

export function formatTimestamp(seconds) {
  return Number.isFinite(seconds) ? new Date(seconds * 1000).toISOString().replace('T', ' ').replace('Z', ' UTC') : '';
}

export function agentOption(agent) {
  const server = {available: 'control server on', not_enabled: 'no control server'}[agent.control_server]
    ?? 'control server unavailable';
  return `${agent.agname} — ${server}`;
}
