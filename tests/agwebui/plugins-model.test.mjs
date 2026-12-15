import assert from 'node:assert/strict';
import {test} from 'node:test';
import {loadModule} from './module-loader.mjs';
const {
  LOG_COLUMNS, addBody, agentOption, canControl, controlServerNotice, formatClock, formatDuration,
  formatTimestamp, logAction, logCells, logDetails, logDiffs, logInjectLocation, optionHint,
  parseOptions, pluginRows, removeBody, whereOn,
} = await loadModule('plugins-model.js');

const available = (name, extra = {}) => ({
  name, reference: `/plugins/${name}.py:${name}`, summary: `About ${name}`, options: [], instances: [],
  enabled: false, enabled_in_run: false, enabled_in_configuration: false, ...extra,
});
const agentState = (overrides = {}) => ({
  control_server: {state: 'available', message: ''}, running: false, active: [], configured: [],
  available: [available('alpha'), available('beta', {instances: ['beta'], enabled: true, enabled_in_configuration: true})],
  ...overrides,
});

test('a reachable control server gives switches, any other state gives a reason and no control', () => {
  assert.equal(canControl(agentState()), true);
  assert.equal(controlServerNotice(agentState()), null);
  for (const state of ['not_enabled', 'stopped', 'untrusted', 'unreachable']) {
    const unavailable = agentState({control_server: {state, message: `why ${state}`}});
    assert.equal(canControl(unavailable), false);
    const notice = controlServerNotice(unavailable);
    assert.equal(notice.state, state);
    assert.equal(notice.message, `why ${state}`);
    assert.ok(notice.title.length > 0);
    assert.ok(pluginRows(unavailable).every(row => row.canToggle === false));
  }
  assert.equal(canControl(null), false);
  assert.equal(controlServerNotice(null), null);
});

test('rows list every available plugin with its state and add the instances nothing explains', () => {
  const rows = pluginRows(agentState({active: ['beta', 'mystery'], configured: ['beta']}));
  assert.deepEqual(rows.map(row => [row.kind, row.name, row.enabled]), [
    ['available', 'alpha', false], ['available', 'beta', true], ['other', 'mystery', true],
  ]);
  const mystery = rows[2];
  assert.equal(mystery.inRun, true);
  assert.equal(mystery.inConfiguration, false);
  assert.deepEqual(mystery.instances, ['mystery']);
  assert.ok(rows.every(row => row.canToggle));
  assert.deepEqual(pluginRows(null), []);
});

test('where a plugin is on is said in words', () => {
  assert.match(whereOn({inRun: true, inConfiguration: true}), /running run and in the agent configuration/);
  assert.match(whereOn({inRun: true, inConfiguration: false}), /running run only/);
  assert.match(whereOn({inRun: false, inConfiguration: true}), /next run/);
  assert.equal(whereOn({inRun: false, inConfiguration: false}), 'Off');
});

test('options are one JSON object, empty meaning none', () => {
  assert.deepEqual(parseOptions(''), {ok: true, value: {}});
  assert.deepEqual(parseOptions('   '), {ok: true, value: {}});
  assert.deepEqual(parseOptions(undefined), {ok: true, value: {}});
  assert.deepEqual(parseOptions('{"level": "light", "n": 2}'), {ok: true, value: {level: 'light', n: 2}});
  for (const bad of ['{', '[1]', '3', '"text"', 'null']) {
    const result = parseOptions(bad);
    assert.equal(result.ok, false, bad);
    assert.ok(result.error.length > 0);
  }
});

test('requests carry exactly what the routes take and never any other scope than the two', () => {
  assert.deepEqual(addBody('/p.py:A', {tag: 'x'}, 'run'), {plugin: '/p.py:A', options: {tag: 'x'}, scope: 'run'});
  assert.equal(addBody('/p.py:A', {}, 'anything').scope, 'agent');
  assert.deepEqual(removeBody('alpha', 'agent'), {instance_name: 'alpha', scope: 'agent', withdraw_patches: false});
  assert.deepEqual(removeBody('alpha', 'run', 1), {instance_name: 'alpha', scope: 'run', withdraw_patches: true});
});

test('option hints say the type, the default and the description', () => {
  const base = {name: 'level', annotation: 'str', default: 'heavy', default_is_expression: false, has_default: true, description: 'How strong'};
  assert.equal(optionHint(base), 'level (str) — default "heavy" — How strong');
  assert.match(optionHint({...base, default: 'TABLE', default_is_expression: true, description: ''}), /default computed: TABLE$/);
  assert.match(optionHint({...base, has_default: false, default: null}), /default required/);
});

test('the log table has the six columns in the order a reader scans a row', () => {
  assert.deepEqual(LOG_COLUMNS, ['Time', 'Plugin', 'Action', 'Inject location', 'Event', 'Time taken']);
});

test('an applied row names its handler, its hook point, its event and how long it took', () => {
  const applied = {
    id: '1', type: 'plugin_applied', timestamp: 100, plugin: 'batched_tool_calls',
    payload: {point: 'llm_egress', handler: 'batched_tool_calls.add_calling_rules', duration_s: 0.001852},
  };
  assert.equal(logAction(applied), 'add_calling_rules');
  assert.equal(logInjectLocation(applied), 'llm_egress');
  const cells = logCells(applied);
  assert.equal(cells.length, LOG_COLUMNS.length);
  assert.match(cells[0], /^\d\d:\d\d:\d\d\.\d{3}$/);
  assert.deepEqual(cells.slice(1), ['batched_tool_calls', 'add_calling_rules', 'llm_egress', 'plugin_applied', '1.9 ms']);
});

test('an error row names the handler that failed and a row about the plugin set runs no handler', () => {
  const failed = {type: 'plugin_error', plugin: 'alpha', payload: {plugin: 'alpha.on_request', point: 'llm_egress', error: 'boom'}};
  assert.deepEqual(logCells(failed).slice(1), ['alpha', 'on_request', 'llm_egress', 'plugin_error', '—']);
  const added = {type: 'plugin_added', plugin: 'alpha', payload: {plugin: 'alpha', plugin_type: 'T', position: 1}};
  assert.deepEqual(logCells(added).slice(1), ['alpha', '—', '—', 'plugin_added', '—']);
  assert.equal(logCells({type: 'plugin_applied'})[1], '—');
  assert.equal(logAction({type: 'plugin_applied', payload: {handler: 'bare'}}), 'bare');
});

test('durations are in milliseconds below one second and in seconds from there', () => {
  assert.equal(formatDuration(0.0038), '3.8 ms');
  assert.equal(formatDuration(0), '0.0 ms');
  assert.equal(formatDuration(1), '1.00 s');
  assert.equal(formatDuration(12.5), '12.50 s');
  assert.equal(formatDuration(undefined), '—');
  assert.equal(formatDuration('0.1'), '—');
});

test('details are read only when the row carries them and diffs only when the server sent them', () => {
  assert.deepEqual(logDetails({payload: {details: {a: 1}, trigger: 'always', other: 5}}), {details: {a: 1}, trigger: 'always'});
  assert.deepEqual(logDetails({payload: {}}), {});
  assert.deepEqual(logDetails({}), {});
  assert.deepEqual(logDiffs({diffs: [{added: 1}]}), [{added: 1}]);
  assert.deepEqual(logDiffs({}), []);
  assert.deepEqual(logDiffs({diffs: 'no'}), []);
});

test('times and agents are shown plainly', () => {
  assert.equal(formatTimestamp(0), '1970-01-01 00:00:00.000 UTC');
  assert.equal(formatTimestamp(null), '');
  assert.equal(formatClock(null), '');
  assert.match(formatClock(1797167738.081), /^\d\d:\d\d:\d\d\.\d{3}$/);
  assert.equal(agentOption({agname: 'a', control_server: 'available'}), 'a — control server on');
  assert.equal(agentOption({agname: 'a', control_server: 'not_enabled'}), 'a — no control server');
  assert.equal(agentOption({agname: 'a', control_server: 'stopped'}), 'a — control server unavailable');
});
