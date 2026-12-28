import assert from 'node:assert/strict';
import {after, test} from 'node:test';
import {moduleURL} from './module-loader.mjs';

// plugins.js runs against a small stand-in for the page and for the server, so what it draws,
// what it asks the server and how it reacts to refusals are all checked without a browser.
const base = await moduleURL('plugins.js');
const baseSource = Buffer.from(base.split(',')[1], 'base64').toString();
let runs = 0;
const originals = {};
after(() => {
  for (const [key, descriptor] of Object.entries(originals)) {
    if (descriptor) Object.defineProperty(globalThis, key, descriptor);
    else delete globalThis[key];
  }
});

const plugin = (name, extra = {}) => ({
  name, reference: `/plugins/${name}.py:${name}`, summary: `Summary of ${name}`, instances: [],
  enabled: false, enabled_in_run: false, enabled_in_configuration: false,
  options: [{name: 'level', annotation: 'str', default: 'heavy', default_is_expression: false, has_default: true, description: 'Strength'}],
  ...extra,
});
const stateOf = (overrides = {}) => ({
  agname: 'worker', control_server: {state: 'available', message: ''}, running: false, active: [], configured: [],
  available: [plugin('alpha'), plugin('beta', {instances: ['beta'], enabled: true, enabled_in_configuration: true})],
  ...overrides,
});

function fakePage(location = '') {
  const nodes = new Map();
  const node = id => {
    if (!nodes.has(id)) {
      nodes.set(id, {
        id, innerHTML: '', textContent: '', hidden: false, checked: false, value: '', handlers: {},
        classList: {toggle() {}}, addEventListener(type, handler) {this.handlers[type] = handler;},
      });
    }
    return nodes.get(id);
  };
  return {nodes, node, location: {href: `http://webui/plugins${location}`, search: location}};
}

function fakeServer(routes) {
  const calls = [];
  const fetch = async (url, init = {}) => {
    const method = init.method ?? 'GET';
    const body = init.body ? JSON.parse(init.body) : null;
    calls.push({url, method, body});
    const handler = routes.find(route => route.method === method && route.match(url));
    const answer = handler ? handler.answer({url, body, calls}) : {status: 404, data: {error: 'no route'}};
    return {ok: answer.status < 400, status: answer.status, json: async () => answer.data};
  };
  return {calls, fetch};
}

const settle = async () => {
  for (let index = 0; index < 20; index += 1) await new Promise(resolve => setImmediate(resolve));
};

async function open({routes, location = ''}) {
  const page = fakePage(location);
  const server = fakeServer(routes);
  // The page schedules its log refresh with setTimeout; the tests run the scheduled rounds
  // themselves, so no clock is involved.
  const timers = [];
  const document = {getElementById: page.node, hidden: false};
  const globals = {
    document, location: page.location, fetch: server.fetch,
    setTimeout: callback => {timers.push(callback); return timers.length;},
    history: {replaceState(_state, _title, url) {page.location.href = String(url);}},
  };
  // The page code reads these globals whenever it runs, so they stay in place until the file's
  // tests are done; the tests run one after another.
  for (const [key, value] of Object.entries(globals)) {
    if (!(key in originals)) originals[key] = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, {value, configurable: true, writable: true});
  }
  runs += 1;
  await import(`data:text/javascript;base64,${Buffer.from(`${baseSource}\n// run ${runs}`).toString('base64')}`);
  await settle();
  const click = async (id, targets) => {
    page.node(id).handlers.click({target: {closest: selector => targets[selector] ?? null}});
    await settle();
  };
  const tick = async () => {
    for (const callback of timers.splice(0)) callback();
    await settle();
  };
  return {page, server, click, tick, timers, document, content: () => page.node('plugins-content').innerHTML, node: page.node};
}

const openRow = (ui, id) => ui.click('plugins-content', {'tr[data-log-row]': {dataset: {logRow: id}}});
const get = (pattern, data, status = 200) => ({method: 'GET', match: url => pattern.test(url), answer: () => ({status, data})});
const agentsRoute = (agents = [{agname: 'worker', control_server: 'available'}]) => get(/\/api\/plugins\/agents$/, {agents});
const stateRoute = (state = stateOf()) => get(/\/api\/plugins\/agents\/[^/]+$/, state);
const logsRoute = (page = {entries: [], next_before: null, plugins: []}) => get(/\/logs\?/, page);

test('the page lists agents, selects one with a control server and draws every plugin with its switch', async () => {
  const ui = await open({routes: [agentsRoute([
    {agname: 'quiet', control_server: 'not_enabled'}, {agname: 'worker', control_server: 'available'},
  ]), stateRoute(), logsRoute()]});
  assert.match(ui.node('plugins-agent').innerHTML, /<option value="worker" selected>worker — control server on<\/option>/);
  const html = ui.content();
  assert.match(html, />alpha<\/button><\/h3>/);
  assert.match(html, /role="switch" aria-checked="false" data-index="0"/);
  assert.match(html, /role="switch" aria-checked="true" data-index="1"/);
  assert.doesNotMatch(html, /data-index="\d" disabled/);
  assert.match(html, /Summary of alpha/);
  assert.match(html, /In the agent configuration, for the next run/);
  assert.doesNotMatch(html, /plugin-config/);
  await ui.click('plugins-content', {'[data-card]': {dataset: {card: '0'}}});
  const opened = ui.content();
  assert.match(opened, /<strong>level<\/strong><span>Strength<\/span>/);
  assert.match(opened, /<input type="text" data-card="0" data-option="level" aria-label="level of alpha" value="heavy"/);
  assert.equal(ui.page.location.href.includes('agent=worker'), true);
  assert.equal(ui.node('plugins-status').textContent, 'Plugins of worker');
});

test('a plugin card shows the public name its plugin gives and the switch is named after it', async () => {
  const state = stateOf({available: [plugin('batched_tool_calls', {display_name: 'Batched Tool Calls'}), plugin('plain')]});
  const ui = await open({routes: [agentsRoute(), stateRoute(state), logsRoute()]});
  const html = ui.content();
  assert.match(html, />Batched Tool Calls<\/button><\/h3>/);
  assert.doesNotMatch(html, />batched_tool_calls<\/button><\/h3>/);
  assert.match(html, /aria-label="Batched Tool Calls is off; turn it on"/);
  assert.match(html, />plain<\/button><\/h3>/);
});

test('the log table and the plugin filter show public names while the filter still sends the registered name', async () => {
  const names = {batched_tool_calls: 'Batched Tool Calls', tool_output_compaction: 'Tool output compaction'};
  const entries = [
    {id: '2', type: 'plugin_applied', timestamp: 2, plugin: 'tool_output_compaction', payload: {point: 'tool_output', handler: 'tool_output_compaction.shrink'}},
    {id: '1', type: 'plugin_applied', timestamp: 1, plugin: 'batched_tool_calls', payload: {point: 'llm_egress', handler: 'batched_tool_calls.add_calling_rules'}},
  ];
  const ui = await open({
    routes: [agentsRoute(), stateRoute(), logsRoute({entries, next_before: null, plugins: ['batched_tool_calls', 'tool_output_compaction'], display_names: names})],
    location: '?view=Logs',
  });
  const html = ui.content();
  assert.match(html, /<td title="Tool output compaction">Tool output compaction<\/td>/);
  assert.match(html, /<td title="Batched Tool Calls">Batched Tool Calls<\/td>/);
  assert.match(html, /<option value="batched_tool_calls">Batched Tool Calls<\/option><option value="tool_output_compaction">Tool output compaction<\/option>/);
  ui.node('plugins-content').handlers.change({target: {id: 'log-plugin', value: 'tool_output_compaction'}});
  await settle();
  assert.match(ui.server.calls.filter(call => /\/logs\?/.test(call.url)).at(-1).url, /plugin=tool_output_compaction/);
});

test('turning a plugin on sends its reference, its options and the scope, then shows the new state', async () => {
  let on = false;
  const routes = [
    agentsRoute(),
    {method: 'GET', match: url => /\/agents\/worker$/.test(url), answer: () => ({status: 200, data: stateOf({
      available: [plugin('alpha', on ? {instances: ['alpha'], enabled: true, enabled_in_configuration: true} : {})],
    })})},
    logsRoute(),
    {method: 'POST', match: url => /\/add$/.test(url), answer: () => {on = true; return {status: 200, data: {}};}},
  ];
  const ui = await open({routes});
  ui.node('plugins-content').handlers.change({target: {dataset: {card: '0', option: 'level'}, value: 'light'}});
  ui.node('plugins-scope').handlers.change({target: {value: 'run'}});
  await ui.click('plugins-content', {'.plugin-switch': {dataset: {index: '0'}}});
  const add = ui.server.calls.find(call => call.method === 'POST');
  assert.equal(add.url, '/api/plugins/agents/worker/add');
  assert.deepEqual(add.body, {plugin: '/plugins/alpha.py:alpha', options: {level: 'light'}, scope: 'run'});
  assert.match(ui.content(), /aria-checked="true" data-index="0"/);
  assert.equal(ui.node('plugins-status').textContent, 'Plugins of worker');
});

const switches = [
  {name: 'verbose', annotation: 'bool', default: false, has_default: true, default_is_expression: false, description: ''},
  {name: 'limit', annotation: 'int', default: 3, has_default: true, default_is_expression: false, description: ''},
];
const onState = values => stateOf({available: [plugin('beta', {options: switches, values, instances: ['beta'], enabled: true, enabled_in_run: true})]});
const replaceRoute = {method: 'POST', match: url => /\/replace$/.test(url), answer: () => ({status: 200, data: {}})};
const optionSwitch = checked => ({'.option-switch': {dataset: {card: '0', option: 'verbose'}, getAttribute: () => checked}});

test('a toggle of a plugin that is on replaces it with the new value and its other values', async () => {
  const ui = await open({routes: [agentsRoute(), stateRoute(onState({verbose: false, limit: 7})), logsRoute(), replaceRoute]});
  await ui.click('plugins-content', optionSwitch('false'));
  const post = ui.server.calls.find(call => call.method === 'POST');
  assert.equal(post.url, '/api/plugins/agents/worker/replace');
  assert.deepEqual(post.body.options, {verbose: true, limit: 7});
  assert.equal(post.body.instance_name, 'beta');
});

test('a value that cannot be read is reported and nothing is sent', async () => {
  const ui = await open({routes: [agentsRoute(), stateRoute(onState({verbose: false, limit: 7})), logsRoute(), replaceRoute]});
  await ui.click('plugins-content', {'[data-card]': {dataset: {card: '0'}}});
  ui.node('plugins-content').handlers.change({target: {dataset: {card: '0', option: 'limit'}, value: 'many'}});
  await settle();
  assert.equal(ui.server.calls.some(call => call.method === 'POST'), false);
  assert.match(ui.content(), /role="alert">limit must be a whole number/);
});

test('the options of a running plugin whose agent reports no values cannot be changed', async () => {
  const ui = await open({routes: [agentsRoute(), stateRoute(onState(null)), logsRoute(), replaceRoute]});
  await ui.click('plugins-content', {'[data-card]': {dataset: {card: '0'}}});
  assert.match(ui.content(), /Restart the agent session/);
  assert.match(ui.content(), /aria-label="verbose of beta" disabled/);
});

test('turning a plugin off removes every instance of it, with the scope and the withdraw choice', async () => {
  const ui = await open({routes: [
    agentsRoute(), stateRoute(stateOf({available: [plugin('beta', {instances: ['beta', 'beta_two'], enabled: true, enabled_in_run: true})]})),
    logsRoute(), {method: 'POST', match: url => /\/remove$/.test(url), answer: () => ({status: 200, data: {}})},
  ]});
  ui.node('plugins-withdraw').checked = true;
  await ui.click('plugins-content', {'.plugin-switch': {dataset: {index: '0'}}});
  const removals = ui.server.calls.filter(call => call.method === 'POST');
  assert.deepEqual(removals.map(call => call.url), ['/api/plugins/agents/worker/remove', '/api/plugins/agents/worker/remove']);
  assert.deepEqual(removals.map(call => call.body), [
    {instance_name: 'beta', scope: 'agent', withdraw_patches: true},
    {instance_name: 'beta_two', scope: 'agent', withdraw_patches: true},
  ]);
});

test('a refusal from the control server is shown on the plugin and the plugin stays as it was', async () => {
  const ui = await open({routes: [
    agentsRoute(), stateRoute(), logsRoute(),
    {method: 'POST', match: url => /\/add$/.test(url), answer: () => ({status: 409, data: {error: 'a plugin named "alpha" is already there'}})},
  ]});
  await ui.click('plugins-content', {'.plugin-switch': {dataset: {index: '0'}}});
  assert.match(ui.content(), /role="alert">a plugin named &quot;alpha&quot; is already there/);
  assert.match(ui.content(), /aria-checked="false" data-index="0"/);
  assert.equal(ui.node('plugins-status').textContent.includes('Plugins'), true);
});

test('an agent without a usable control server shows why and has every switch disabled', async () => {
  const state = stateOf({control_server: {state: 'not_enabled', message: 'Enable agconfig.plugin.server_enabled.'}});
  const ui = await open({routes: [agentsRoute([{agname: 'worker', control_server: 'not_enabled'}]), stateRoute(state), logsRoute()]});
  const notice = ui.node('plugins-notice');
  assert.equal(notice.hidden, false);
  assert.match(notice.innerHTML, /Plugin control server not enabled/);
  assert.match(notice.innerHTML, /Enable agconfig\.plugin\.server_enabled\./);
  assert.equal([...ui.content().matchAll(/data-index="\d" disabled/g)].length, 2);
  await ui.click('plugins-content', {'.plugin-switch': {dataset: {index: '0'}}});
  assert.equal(ui.server.calls.some(call => call.method === 'POST'), false);
});

test('no agents and a failing server are said plainly', async () => {
  const none = await open({routes: [agentsRoute([]), logsRoute()]});
  assert.match(none.content(), /No agents are registered/);
  const broken = await open({routes: [get(/\/api\/plugins\/agents$/, {error: 'broken'}, 500)]});
  assert.equal(broken.node('plugins-status').textContent, 'broken');
});

test('every name a log or an agent carries is escaped before it is put in the page', async () => {
  const hostile = '<img src=x onerror=alert(1)>';
  const diff = {
    block_type: hostile, role: hostile, added: 1, removed: 1, unchanged: false,
    hunks: [{header: hostile, lines: [
      {kind: 'remove', old: 1, new: null, text: hostile, marks: [[0, 4]]},
      {kind: 'add', old: null, new: 1, text: hostile},
    ]}],
  };
  const entry = {id: '2', type: 'plugin_applied', timestamp: 1, plugin: hostile, diffs: [diff, {unavailable: hostile}], payload: {point: hostile, handler: `${hostile}.${hostile}`, details: {note: hostile}, patches: [{original: hostile}]}};
  const ui = await open({
    routes: [agentsRoute([{agname: hostile, control_server: 'available'}]),
      stateRoute(stateOf({available: [plugin(hostile)]})), logsRoute({entries: [entry], next_before: null, plugins: [hostile]})],
    location: '?view=Logs',
  });
  await openRow(ui, '2');
  const everything = ui.content() + ui.node('plugins-agent').innerHTML + ui.node('plugins-notice').innerHTML;
  assert.equal(everything.includes('<img'), false);
  assert.match(everything, /&lt;img src=x onerror=alert\(1\)&gt;/);
});

test('the log view is a table with one row per entry, filters by plugin and pages to older rows', async () => {
  const first = {entries: [
    {id: '3', type: 'plugin_error', timestamp: 3, plugin: 'alpha', payload: {plugin: 'alpha.on_request', point: 'llm_egress', error: 'boom'}},
    {id: '2', type: 'plugin_applied', timestamp: 2, plugin: 'beta', payload: {point: 'tool_output', handler: 'beta.shrink', duration_s: 0.0038, patch_count: 1, patches: [{original: 'o'}], details: {chars_before: 9}}},
  ], next_before: '2', plugins: ['alpha', 'beta']};
  const older = {entries: [{id: '1', type: 'plugin_added', timestamp: 1, plugin: 'beta', payload: {plugin_type: 'T'}}], next_before: null, plugins: ['alpha', 'beta']};
  const ui = await open({
    routes: [agentsRoute(), stateRoute(), {method: 'GET', match: url => /\/logs\?/.test(url), answer: ({url}) => ({status: 200, data: /before=2/.test(url) ? older : first})}],
    location: '?view=Logs',
  });
  let html = ui.content();
  assert.deepEqual([...html.matchAll(/<th scope="col">([^<]+)<\/th>/g)].map(match => match[1]),
    ['Time', 'Plugin', 'Action', 'Inject location', 'Event', 'Effect', 'Time taken']);
  assert.match(html, /<tr class="log-row error" data-log-row="3">/);
  assert.match(html, /<td title="shrink">shrink<\/td><td title="tool_output">tool_output<\/td><td title="plugin_applied">plugin_applied<\/td><td title="—">—<\/td><td title="3.8 ms">3.8 ms<\/td>/);
  assert.match(html, /<td title="on_request">on_request<\/td>/);
  assert.doesNotMatch(html, /class="log-detail"/);
  assert.match(html, /id="log-older"/);
  assert.match(html, /<option value="alpha">alpha<\/option><option value="beta">beta<\/option>/);
  await ui.click('plugins-content', {'#log-older': {}});
  html = ui.content();
  assert.equal([...html.matchAll(/<tr class="log-row/g)].length, 3);
  assert.doesNotMatch(html, /id="log-older"/);
  ui.node('plugins-content').handlers.change({target: {id: 'log-plugin', value: 'beta'}});
  await settle();
  const filtered = ui.server.calls.filter(call => /\/logs\?/.test(call.url)).at(-1);
  assert.match(filtered.url, /plugin=beta/);
  assert.match(ui.page.location.href, /plugin=beta/);
});

test('the effect column names the tools a response called and the lines a context edit added and removed', async () => {
  const entries = [
    {id: '3', type: 'plugin_applied', timestamp: 3, plugin: 'batched_tool_calls', payload: {point: 'llm_ingress', handler: 'batched_tool_calls.record_tool_calls', details: {tools: ['Read', 'Grep'], tool_call_count: 2, batched: true}}},
    {id: '2', type: 'plugin_applied', timestamp: 2, plugin: 'batched_tool_calls', payload: {point: 'llm_ingress', handler: 'batched_tool_calls.record_tool_calls', details: {tools: ['Bash'], tool_call_count: 1, batched: false}}},
    {id: '1', type: 'plugin_applied', timestamp: 1, plugin: 'beta', diffs: [{added: 2, removed: 17, unchanged: false, hunks: []}], payload: {point: 'tool_output', handler: 'beta.shrink', patch_count: 1}},
  ];
  const ui = await open({routes: [agentsRoute(), stateRoute(), logsRoute({entries, next_before: null, plugins: ['batched_tool_calls', 'beta']})], location: '?view=Logs'});
  const html = ui.content();
  assert.match(html, /<td title="2 calls, batched: Read, Grep">2 calls, batched: Read, Grep<\/td>/);
  assert.match(html, /<td title="1 call, not batched: Bash">1 call, not batched: Bash<\/td>/);
  assert.match(html, /<td title="\+2 -17 lines"><b class="added">\+2<\/b> <b class="removed">-17<\/b> lines<\/td>/);
});

test('a row opens to its details and diffs and closes again when it is clicked again', async () => {
  const entry = {id: '2', type: 'plugin_applied', timestamp: 2, plugin: 'beta', payload: {point: 'tool_output', handler: 'beta.shrink', trigger: 'always', details: {chars_before: 9}}};
  const ui = await open({routes: [agentsRoute(), stateRoute(), logsRoute({entries: [entry], next_before: null, plugins: ['beta']})], location: '?view=Logs'});
  assert.match(ui.content(), /aria-expanded="false"/);
  await openRow(ui, '2');
  assert.match(ui.content(), /aria-expanded="true"/);
  assert.match(ui.content(), /<tr class="log-detail">/);
  assert.match(ui.content(), /&quot;chars_before&quot;: 9|"chars_before": 9/);
  assert.match(ui.content(), /Whole record/);
  await openRow(ui, '2');
  assert.doesNotMatch(ui.content(), /class="log-detail"/);
});

const diffOf = (overrides = {}) => ({
  block_type: 'tool_result', role: 'tool', added: 1, removed: 1, unchanged: false,
  hunks: [{header: '@@ -3,3 +3,3 @@', lines: [
    {kind: 'context', old: 3, new: 3, text: 'same line'},
    {kind: 'remove', old: 4, new: null, text: 'total: 10  ', marks: [[9, 11]]},
    {kind: 'add', old: null, new: 4, text: 'total: 10'},
  ]}],
  ...overrides,
});

test('a context edit is drawn as a diff with line numbers, signs, added and removed lines and marked characters', async () => {
  const entry = {id: '2', type: 'plugin_applied', timestamp: 2, plugin: 'beta', diffs: [diffOf()], payload: {point: 'tool_output', handler: 'beta.shrink'}};
  const ui = await open({routes: [agentsRoute(), stateRoute(), logsRoute({entries: [entry], next_before: null, plugins: ['beta']})], location: '?view=Logs'});
  await openRow(ui, '2');
  const html = ui.content();
  assert.match(html, /<details class="diff" data-log="2:diff:0"><summary class="diff-head"><span>tool_result · tool<\/span><span class="diff-stat"><b class="added">\+1<\/b> <b class="removed">-1<\/b><\/span><\/summary>/);
  assert.match(html, /<tr class="diff-hunk"><td colspan="4">@@ -3,3 \+3,3 @@<\/td><\/tr>/);
  assert.match(html, /<tr class="diff-line context"><td class="diff-number">3<\/td><td class="diff-number">3<\/td><td class="diff-sign"><\/td><td class="diff-code">same line<\/td><\/tr>/);
  assert.match(html, /<tr class="diff-line remove"><td class="diff-number">4<\/td><td class="diff-number"><\/td><td class="diff-sign">-<\/td><td class="diff-code">total: 10<mark>  <\/mark><\/td><\/tr>/);
  assert.match(html, /<tr class="diff-line add"><td class="diff-number"><\/td><td class="diff-number">4<\/td><td class="diff-sign">\+<\/td><td class="diff-code">total: 10<\/td><\/tr>/);
});

test('a patch with no readable blocks, no text change says so', async () => {
  const diffs = [
    {unavailable: 'the blocks of this patch are not in the data log'},
    {block_type: 'text', role: 'user', unchanged: true, added: 0, removed: 0, hunks: []},
    diffOf(),
  ];
  const entry = {id: '2', type: 'plugin_applied', timestamp: 2, plugin: 'beta', diffs, payload: {point: 'llm_egress'}};
  const ui = await open({routes: [agentsRoute(), stateRoute(), logsRoute({entries: [entry], next_before: null, plugins: ['beta']})], location: '?view=Logs'});
  await openRow(ui, '2');
  const html = ui.content();
  assert.match(html, /<p class="diff-note">the blocks of this patch are not in the data log<\/p>/);
  assert.match(html, /<p class="diff-note">The text of this block is unchanged\.<\/p>/);
  assert.equal([...html.matchAll(/class="diff-head"/g)].length, 3);
});

test('the view tabs switch between the plugins and their log', async () => {
  const ui = await open({routes: [agentsRoute(), stateRoute(), logsRoute()]});
  assert.match(ui.node('plugins-views').innerHTML, /data-view="Plugins" class="active"/);
  ui.node('plugins-views').handlers.click({target: {closest: () => ({dataset: {view: 'Logs'}})}});
  assert.match(ui.node('plugins-views').innerHTML, /data-view="Logs" class="active"/);
  assert.match(ui.content(), /log-toolbar/);
  assert.match(ui.page.location.href, /view=Logs/);
});

const logRow = (id, extra = {}) => ({id, type: 'plugin_applied', timestamp: Number(id), plugin: 'alpha', payload: {point: 'llm_egress', patch_count: 1, patches: [{original: 'o'}]}, ...extra});
const afterUrl = url => /[?&]after=/.test(url);

// A log route whose first page is `initial` and whose later rounds (the ones that ask for rows
// after the newest) answer with whatever `later` holds at that moment.
function growingLog(initial, later) {
  return {method: 'GET', match: url => /\/logs\?/.test(url), answer: ({url}) => ({
    status: afterUrl(url) ? (later.status ?? 200) : 200,
    data: afterUrl(url)
      ? {entries: later.entries, next_before: later.next_before ?? null, plugins: ['alpha', 'beta']}
      : {entries: initial, next_before: null, plugins: ['alpha', 'beta']},
  })};
}
const shownLogIds = html => [...html.matchAll(/<tr class="log-row[^"]*" data-log-row="([^"]+)"/g)].map(match => match[1]);

test('the shown log asks for rows after its newest row on a timer and puts new rows first without a click', async () => {
  const later = {entries: []};
  const ui = await open({routes: [agentsRoute(), stateRoute(), growingLog([logRow('2'), logRow('1')], later)], location: '?view=Logs'});
  assert.equal(ui.timers.length, 1);
  assert.deepEqual(shownLogIds(ui.content()), ['2', '1']);
  await ui.tick();
  const asked = ui.server.calls.filter(call => afterUrl(call.url));
  assert.equal(asked.length, 1);
  assert.match(asked[0].url, /after=2/);
  assert.deepEqual(shownLogIds(ui.content()), ['2', '1']);
  later.entries = [logRow('4'), logRow('3')];
  await ui.tick();
  assert.deepEqual(shownLogIds(ui.content()), ['4', '3', '2', '1']);
  assert.match(ui.content(), /<tr class="log-row arrived" data-log-row="4"/);
  assert.doesNotMatch(ui.content(), /<tr class="log-row arrived" data-log-row="2"/);
  assert.match(ui.content(), /4 shown, newest first, updating live/);
  assert.equal(ui.timers.length, 1);
  await ui.tick();
  assert.match(ui.server.calls.filter(call => afterUrl(call.url)).at(-1).url, /after=4/);
});

test('a row the reader opened stays open when new rows arrive', async () => {
  const later = {entries: []};
  const ui = await open({routes: [agentsRoute(), stateRoute(), growingLog([logRow('2')], later)], location: '?view=Logs'});
  await openRow(ui, '2');
  ui.node('plugins-content').handlers.toggle({target: {dataset: {log: '2:record'}, open: true}});
  later.entries = [logRow('3')];
  await ui.tick();
  assert.deepEqual(shownLogIds(ui.content()), ['3', '2']);
  assert.equal([...ui.content().matchAll(/<tr class="log-detail">/g)].length, 1);
  assert.match(ui.content(), /data-log-row="2"><td[^>]*><button class="log-toggle" aria-expanded="true"/);
  assert.match(ui.content(), /data-log="2:record" open>/);
  await openRow(ui, '2');
  later.entries = [logRow('4')];
  await ui.tick();
  assert.doesNotMatch(ui.content(), /class="log-detail"/);
});

test('a log that is not on screen is kept up to date and shown when its tab opens', async () => {
  const later = {entries: []};
  const ui = await open({routes: [agentsRoute(), stateRoute(), growingLog([logRow('2')], later)]});
  const before = ui.content();
  later.entries = [logRow('3')];
  await ui.tick();
  assert.equal(ui.content(), before);
  ui.node('plugins-views').handlers.click({target: {closest: () => ({dataset: {view: 'Logs'}})}});
  assert.deepEqual(shownLogIds(ui.content()), ['3', '2']);
});

test('a hidden page asks for nothing and keeps its schedule', async () => {
  const ui = await open({routes: [agentsRoute(), stateRoute(), growingLog([logRow('2')], {entries: []})], location: '?view=Logs'});
  ui.document.hidden = true;
  await ui.tick();
  assert.equal(ui.server.calls.some(call => afterUrl(call.url)), false);
  assert.equal(ui.timers.length, 1);
  ui.document.hidden = false;
  await ui.tick();
  assert.equal(ui.server.calls.some(call => afterUrl(call.url)), true);
});

test('more new rows than a page hold reload the log from its newest rows', async () => {
  const later = {entries: [logRow('9')], next_before: '9'};
  const ui = await open({routes: [agentsRoute(), stateRoute(), growingLog([logRow('2')], later)], location: '?view=Logs'});
  await ui.tick();
  const logCalls = ui.server.calls.filter(call => /\/logs\?/.test(call.url));
  assert.equal(afterUrl(logCalls.at(-2).url), true);
  assert.equal(afterUrl(logCalls.at(-1).url), false);
});

test('a refused or failing refresh leaves the log as it was and tries again on the next round', async () => {
  const later = {entries: [], status: 500};
  const ui = await open({routes: [agentsRoute(), stateRoute(), growingLog([logRow('2')], later)], location: '?view=Logs'});
  const before = ui.content();
  await ui.tick();
  assert.equal(ui.content(), before);
  assert.equal(ui.timers.length, 1);
  later.status = 200;
  later.entries = [logRow('3')];
  await ui.tick();
  assert.deepEqual(shownLogIds(ui.content()), ['3', '2']);
});

const idsUrl = url => /[?&]ids=/.test(url);
const waitingDiff = {unavailable: 'the blocks of this patch are not in the data log', pending: true};

// A route that answers a read of rows by id with `rows.current` at that moment.
const rowsByIdRoute = rows => ({method: 'GET', match: idsUrl, answer: () => ({
  status: 200, data: {entries: rows.current, next_before: null, plugins: ['alpha', 'beta']},
})});

test('a row whose diff waits for blocks is read again until the blocks are there, and an open row stays open', async () => {
  const waiting = logRow('2', {diffs: [waitingDiff]});
  const rows = {current: [waiting]};
  const ui = await open({routes: [agentsRoute(), stateRoute(), rowsByIdRoute(rows), growingLog([waiting, logRow('1')], {entries: []})], location: '?view=Logs'});
  await openRow(ui, '2');
  assert.doesNotMatch(ui.content(), /<b class="added">/);
  await ui.tick();
  assert.match(ui.server.calls.filter(call => idsUrl(call.url)).at(-1).url, /ids=2$/);
  assert.doesNotMatch(ui.content(), /<b class="added">/);
  rows.current = [logRow('2', {diffs: [diffOf()]})];
  await ui.tick();
  assert.match(ui.content(), /<td title="\+1 -1 lines"><b class="added">\+1<\/b> <b class="removed">-1<\/b> lines<\/td>/);
  assert.match(ui.content(), /class="diff-head"/);
  assert.doesNotMatch(ui.content(), /not in the data log/);
  assert.match(ui.content(), /data-log-row="2"><td[^>]*><button class="log-toggle" aria-expanded="true"/);
  const asked = ui.server.calls.filter(call => idsUrl(call.url)).length;
  await ui.tick();
  assert.equal(ui.server.calls.filter(call => idsUrl(call.url)).length, asked);
});

test('rows with nothing pending cause no read by id', async () => {
  const ui = await open({routes: [agentsRoute(), stateRoute(), growingLog([logRow('2', {diffs: [diffOf()]}), logRow('1')], {entries: []})], location: '?view=Logs'});
  await ui.tick();
  await ui.tick();
  assert.equal(ui.server.calls.some(call => idsUrl(call.url)), false);
});

test('only the rows that wait are read again, and a failed read leaves the log as it was', async () => {
  const failing = {method: 'GET', match: idsUrl, answer: () => ({status: 500, data: {error: 'broken'}})};
  const ui = await open({routes: [agentsRoute(), stateRoute(), failing, growingLog([logRow('3', {diffs: [waitingDiff]}), logRow('2', {diffs: [diffOf()]}), logRow('1', {diffs: [waitingDiff]})], {entries: []})], location: '?view=Logs'});
  const before = ui.content();
  await ui.tick();
  assert.match(ui.server.calls.filter(call => idsUrl(call.url)).at(-1).url, /ids=3%2C1$/);
  assert.equal(ui.content(), before);
});

test('a row whose blocks never arrive is read again only a bounded number of times', async () => {
  const waiting = logRow('2', {diffs: [waitingDiff]});
  const rows = {current: [waiting]};
  const ui = await open({routes: [agentsRoute(), stateRoute(), rowsByIdRoute(rows), growingLog([waiting], {entries: []})], location: '?view=Logs'});
  for (let round = 0; round < 450; round += 1) await ui.tick();
  assert.equal(ui.server.calls.filter(call => idsUrl(call.url)).length, 400);
});

test('the plugin filter applies to the rounds that ask for new rows', async () => {
  const ui = await open({routes: [agentsRoute(), stateRoute(), growingLog([logRow('2')], {entries: []})], location: '?view=Logs&plugin=alpha'});
  await ui.tick();
  assert.match(ui.server.calls.filter(call => afterUrl(call.url)).at(-1).url, /plugin=alpha/);
});

test('an edit made in steps shows the diff of each step in order before the whole change', async () => {
  const entry = {id: '2', type: 'plugin_applied', timestamp: 2, plugin: 'beta', diffs: [diffOf()],
    step_diffs: [diffOf({name: 'M1 layout cleanup'}), diffOf({name: 'M3 repeated multi-line blocks'})],
    payload: {point: 'tool_output', handler: 'beta.shrink'}};
  const ui = await open({routes: [agentsRoute(), stateRoute(), logsRoute({entries: [entry], next_before: null, plugins: ['beta']})], location: '?view=Logs'});
  await openRow(ui, '2');
  const heads = [...ui.content().matchAll(/class="diff-head"><span>([^<]+)<\/span>/g)].map(match => match[1]);
  assert.deepEqual(heads, ['Step 1: M1 layout cleanup', 'Step 2: M3 repeated multi-line blocks', 'All steps together']);
  assert.match(ui.content(), /<details class="diff" data-log="2:step:0"><summary/);
  ui.node('plugins-content').handlers.toggle({target: {dataset: {log: '2:step:0'}, open: true}});
  await openRow(ui, '2');
  await openRow(ui, '2');
  assert.match(ui.content(), /<details class="diff" data-log="2:step:0" open>/);
  assert.match(ui.content(), /<details class="diff" data-log="2:step:1"><summary/);
});

test('an agent with an empty log leaves the Plugins view alone while the log refreshes', async () => {
  const ui = await open({routes: [agentsRoute(), stateRoute(), logsRoute()]});
  const content = ui.node('plugins-content');
  let draws = 0;
  let html = content.innerHTML;
  Object.defineProperty(content, 'innerHTML', {get: () => html, set: value => {draws += 1; html = value;}});
  await ui.tick();
  await ui.tick();
  assert.equal(draws, 0);
});

test('an empty log is drawn again only once there is something to show', async () => {
  let page = {entries: [], next_before: null, plugins: []};
  const logs = {method: 'GET', match: url => /\/logs\?/.test(url), answer: () => ({status: 200, data: page})};
  const ui = await open({location: '?view=Logs', routes: [agentsRoute(), stateRoute(), logs]});
  const content = ui.node('plugins-content');
  let draws = 0;
  let html = content.innerHTML;
  Object.defineProperty(content, 'innerHTML', {get: () => html, set: value => {draws += 1; html = value;}});
  await ui.tick();
  assert.equal(draws, 0);
  page = {
    entries: [{id: '1', type: 'plugin_added', timestamp: 1, plugin: 'alpha', payload: {plugin: 'alpha'}}],
    next_before: null, plugins: ['alpha'],
  };
  await ui.tick();
  assert.equal(draws, 1);
  assert.match(html, /plugin_added/);
});
