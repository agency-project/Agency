import assert from 'node:assert/strict';
import {test} from 'node:test';
import {loadModule} from './module-loader.mjs';
const {
  LOG_COLUMNS, addBody, agentOption, canControl, controlServerNotice, formatClock, formatDuration,
  formatTimestamp, logAction, logCells, logDetails, logDiffs, logEffect, logEffectSegments, logInjectLocation, optionKind, optionText, optionValue,
  editedOptions, parseOption, pendingLogIds, pluginLabel, pluginRows, removeBody, replaceBody, whereOn,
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

test('a row shows the public name its plugin gives, else the registered name, and an unexplained instance shows its own name', () => {
  const rows = pluginRows(agentState({
    available: [available('alpha', {display_name: 'Alpha Plugin'}), available('beta')],
    active: ['mystery'],
  }));
  assert.deepEqual(rows.map(row => [row.name, row.displayName]), [
    ['alpha', 'Alpha Plugin'], ['beta', 'beta'], ['mystery', 'mystery'],
  ]);
});

test('where a plugin is on is said in words', () => {
  assert.match(whereOn({inRun: true, inConfiguration: true}), /running run and in the agent configuration/);
  assert.match(whereOn({inRun: true, inConfiguration: false}), /running run only/);
  assert.match(whereOn({inRun: false, inConfiguration: true}), /next run/);
  assert.equal(whereOn({inRun: false, inConfiguration: false}), 'Off');
});

test('each option gets the control its type calls for', () => {
  const kind = annotation => optionKind({annotation});
  assert.deepEqual(['bool', 'int', 'float', 'str', 'str | None', 'list[str]'].map(kind),
    ['toggle', 'number', 'number', 'text', 'text', 'json']);
});

test('an option shows the running value, else a literal default', () => {
  const option = {name: 'level', annotation: 'str', default: 'heavy', has_default: true, default_is_expression: false};
  assert.equal(optionValue({values: {level: 'light'}}, option), 'light');
  assert.equal(optionValue({values: null}, option), 'heavy');
  assert.equal(optionValue({}, {...option, default: 'RULES', default_is_expression: true}), null);
  assert.equal(optionText(option, null), '');
  assert.equal(optionText({annotation: 'list[str]'}, ['a']), '["a"]');
});

test('what a control holds is read as the type of its option', () => {
  const of = (annotation, raw) => parseOption({name: 'n', annotation}, raw);
  assert.deepEqual(of('int', '3'), {ok: true, value: 3});
  assert.equal(of('int', '3.5').ok, false);
  assert.equal(of('int', '').ok, false);
  assert.deepEqual(of('int | None', ' '), {ok: true, value: null});
  assert.deepEqual(of('bool', false), {ok: true, value: false});
  assert.deepEqual(of('str', ''), {ok: true, value: ''});
  assert.equal(of('list[str]', '[').ok, false);
  const options = [{name: 'a', annotation: 'int'}, {name: 'b', annotation: 'str'}];
  assert.deepEqual(editedOptions(options, {b: 'x'}), {ok: true, value: {b: 'x'}});
  assert.deepEqual(editedOptions(options), {ok: true, value: {}});
  assert.equal(editedOptions(options, {a: 'x'}).ok, false);
  assert.deepEqual(replaceBody('beta', '/p.py:B', {a: 1}, 'run'),
    {instance_name: 'beta', plugin: '/p.py:B', options: {a: 1}, scope: 'run', withdraw_patches: false});
});

test('the log table has the seven columns in the order a reader scans a row', () => {
  assert.deepEqual(LOG_COLUMNS, ['Time', 'Plugin', 'Action', 'Inject location', 'Event', 'Effect', 'Time taken']);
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
  assert.deepEqual(cells.slice(1), ['batched_tool_calls', 'add_calling_rules', 'llm_egress', 'plugin_applied', '—', '1.9 ms']);
});

test('the plugin column shows the public name of the plugin type when the server gave one', () => {
  const row = {type: 'plugin_applied', plugin: 'batched_tool_calls', payload: {handler: 'add_calling_rules'}};
  const names = {batched_tool_calls: 'Batched Tool Calls'};
  assert.equal(logCells(row, names)[1], 'Batched Tool Calls');
  assert.equal(logCells(row, {})[1], 'batched_tool_calls');
  assert.equal(logCells(row)[1], 'batched_tool_calls');
  assert.equal(logCells({type: 'plugin_applied'}, names)[1], '—');
  assert.equal(pluginLabel('custom_instance', names), 'custom_instance');
  assert.equal(pluginLabel('batched_tool_calls', names), 'Batched Tool Calls');
  assert.equal(pluginLabel('batched_tool_calls', undefined), 'batched_tool_calls');
});

test('an error row names the handler that failed and a row about the plugin set runs no handler', () => {
  const failed = {type: 'plugin_error', plugin: 'alpha', payload: {plugin: 'alpha.on_request', point: 'llm_egress', error: 'boom'}};
  assert.deepEqual(logCells(failed).slice(1), ['alpha', 'on_request', 'llm_egress', 'plugin_error', '—', '—']);
  const added = {type: 'plugin_added', plugin: 'alpha', payload: {plugin: 'alpha', plugin_type: 'T', position: 1}};
  assert.deepEqual(logCells(added).slice(1), ['alpha', '—', '—', 'plugin_added', '—', '—']);
  assert.equal(logCells({type: 'plugin_applied'})[1], '—');
  assert.equal(logAction({type: 'plugin_applied', payload: {handler: 'bare'}}), 'bare');
});

test('the effect of a row says which tools a response called and whether they were batched', () => {
  const calls = tools => ({type: 'plugin_applied', payload: {details: {tools, tool_call_count: tools.length, batched: tools.length > 1}}});
  assert.equal(logEffect(calls(['Read', 'Grep', 'Read'])), '3 calls, batched: Read, Grep, Read');
  assert.equal(logEffect(calls(['Bash'])), '1 call, not batched: Bash');
  assert.equal(logCells(calls(['Bash']))[5], '1 call, not batched: Bash');
});

test('the effect of a context edit is the lines it added and removed, summed over its diffs', () => {
  const diff = (added, removed, extra = {}) => ({added, removed, unchanged: false, hunks: [], ...extra});
  assert.equal(logEffect({type: 'plugin_applied', diffs: [diff(2, 17)], payload: {patch_count: 1}}), '+2 -17 lines');
  assert.equal(logEffect({type: 'plugin_applied', diffs: [diff(2, 17), diff(1, 4)], payload: {patch_count: 2}}), '+3 -21 lines');
  assert.equal(logEffect({type: 'plugin_applied', diffs: [diff(3, 0)], payload: {patch_count: 1}}), '+3 -0 lines');
  assert.equal(logEffect({type: 'plugin_applied', diffs: [diff(0, 0, {unchanged: true})], payload: {patch_count: 1}}), '+0 -0 lines');
  assert.equal(logEffect({type: 'plugin_applied', diffs: [diff(2, 17), {unavailable: 'blocks missing'}], payload: {patch_count: 2}}), '+2 -17 lines');
  assert.equal(logEffect({type: 'plugin_applied', diffs: [diff(2, 17)], payload: {patch_count: 25}}), '+2 -17 lines (first 1 of 25 patches)');
});

test('the added and removed line counts of a context edit are marked so the page can draw them green and red', () => {
  const entry = {type: 'plugin_applied', diffs: [{added: 2, removed: 17, unchanged: false, hunks: []}], payload: {patch_count: 1}};
  assert.deepEqual(logEffectSegments(entry), [
    {text: '+2', kind: 'added'}, {text: ' '}, {text: '-17', kind: 'removed'}, {text: ' lines'},
  ]);
  const calls = {type: 'plugin_applied', payload: {details: {tools: ['Bash'], batched: false}}};
  assert.ok(logEffectSegments(calls).every(part => part.kind === undefined));
});

test('a row with neither tool calls nor diffs has no effect to show', () => {
  assert.equal(logEffect({type: 'plugin_added', payload: {plugin_type: 'T'}}), '—');
  assert.equal(logEffect({type: 'plugin_applied', diffs: [{unavailable: 'x'}], payload: {}}), '—');
  assert.equal(logEffect({type: 'plugin_applied'}), '—');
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

test('the rows whose diffs wait for blocks are the rows with a pending diff', () => {
  const waiting = {id: '3', diffs: [{added: 1, removed: 0}, {unavailable: 'x', pending: true}]};
  const missing = {id: '2', diffs: [{unavailable: 'the patch record is not readable'}]};
  const done = {id: '1', diffs: [{added: 1, removed: 1}]};
  assert.deepEqual(pendingLogIds([waiting, missing, done, {id: '0'}]), ['3']);
  assert.deepEqual(pendingLogIds([]), []);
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

test('an option with choices is a drop-down that reads only those choices', () => {
  const option = {name: 'level', annotation: "Literal['light', 'heavy']", choices: ['light', 'heavy']};
  assert.equal(optionKind(option), 'choice');
  assert.deepEqual(parseOption(option, 'heavy'), {ok: true, value: 'heavy'});
  assert.equal(parseOption(option, 'other').ok, false);
});
