import assert from 'node:assert/strict';
import {test} from 'node:test';
import {loadModule} from './module-loader.mjs';
const {
  addBody, agentOption, canControl, controlServerNotice, formatTimestamp, logDetails, logLabel, logPatches,
  logSummary, optionHint, parseOptions, pluginRows, removeBody, whereOn,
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

test('a log row is summarized from whichever fields it has', () => {
  const applied = {type: 'plugin_applied', payload: {point: 'llm_egress', handler: 'x.handle', patch_count: 2, duration_s: 0.01}};
  assert.equal(logLabel(applied), 'Applied');
  assert.equal(logSummary(applied), 'llm_egress · x.handle · 2 patches · 0.01s');
  assert.equal(logSummary({type: 'plugin_applied', payload: {patches: [1]}}), '1 patch');
  assert.equal(logSummary({type: 'plugin_applied', payload: {}}), 'Changed something');
  assert.equal(logSummary({type: 'plugin_error', payload: {point: 'tool_output', error: 'ValueError: no'}}), 'tool_output · ValueError: no');
  assert.equal(logSummary({type: 'plugin_added', payload: {plugin_type: 'T', position: 1}}), 'Added to the run · T · position 1');
  assert.match(logSummary({type: 'plugin_removed', payload: {withdrawn_patches: 3}}), /3 patches withdrawn/);
  assert.match(logSummary({type: 'plugin_replaced', payload: {plugin_type: 'T'}}), /Replaced/);
  assert.equal(logSummary({type: 'something_else', payload: {}}), 'something_else');
  assert.equal(logSummary({type: 'plugin_applied'}), 'Changed something');
  assert.equal(logLabel({type: 'other'}), 'other');
});

test('details and patches are read only when the row carries them', () => {
  assert.deepEqual(logDetails({payload: {details: {a: 1}, trigger: 'always', other: 5}}), {details: {a: 1}, trigger: 'always'});
  assert.deepEqual(logDetails({payload: {}}), {});
  assert.deepEqual(logDetails({}), {});
  assert.equal(logPatches({payload: {}}), null);
  assert.deepEqual(logPatches({payload: {patches: [{a: 1}], patch_count: 9, patches_omitted: 8}}), {patches: [{a: 1}], omitted: 8, count: 9});
  assert.deepEqual(logPatches({payload: {patches: [1, 2]}}), {patches: [1, 2], omitted: 0, count: 2});
});

test('times and agents are shown plainly', () => {
  assert.equal(formatTimestamp(0), '1970-01-01 00:00:00.000 UTC');
  assert.equal(formatTimestamp(null), '');
  assert.equal(agentOption({agname: 'a', control_server: 'available'}), 'a — control server on');
  assert.equal(agentOption({agname: 'a', control_server: 'not_enabled'}), 'a — no control server');
  assert.equal(agentOption({agname: 'a', control_server: 'stopped'}), 'a — control server unavailable');
});
