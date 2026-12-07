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
  const globals = {
    document: {getElementById: page.node}, location: page.location, fetch: server.fetch,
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
  return {page, server, click, content: () => page.node('plugins-content').innerHTML, node: page.node};
}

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
  assert.match(html, /<h3>alpha<\/h3>/);
  assert.match(html, /role="switch" aria-checked="false" data-index="0"/);
  assert.match(html, /role="switch" aria-checked="true" data-index="1"/);
  assert.doesNotMatch(html, /data-index="\d" disabled/);
  assert.match(html, /Summary of alpha/);
  assert.match(html, /In the agent configuration, for the next run/);
  assert.match(html, /level \(str\) — default &quot;heavy&quot; — Strength|level \(str\) — default "heavy" — Strength/);
  assert.equal(ui.node('plugins-notice').hidden, true);
  assert.equal(ui.page.location.href.includes('agent=worker'), true);
  assert.equal(ui.node('plugins-status').textContent, 'Plugins of worker');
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
  const area = ui.node('plugins-content').handlers;
  area.input({target: {closest: selector => selector === 'textarea[data-options]' ? {dataset: {options: '0'}, value: '{"level": "light"}'} : null}});
  ui.node('plugins-scope').handlers.change({target: {value: 'run'}});
  await ui.click('plugins-content', {'.plugin-switch': {dataset: {index: '0'}}});
  const add = ui.server.calls.find(call => call.method === 'POST');
  assert.equal(add.url, '/api/plugins/agents/worker/add');
  assert.deepEqual(add.body, {plugin: '/plugins/alpha.py:alpha', options: {level: 'light'}, scope: 'run'});
  assert.match(ui.content(), /aria-checked="true" data-index="0"/);
  assert.equal(ui.node('plugins-status').textContent, 'Plugins of worker');
});

test('options that are not a JSON object are reported and nothing is sent', async () => {
  const ui = await open({routes: [agentsRoute(), stateRoute(), logsRoute()]});
  ui.node('plugins-content').handlers.input({target: {closest: selector => selector === 'textarea[data-options]' ? {dataset: {options: '0'}, value: '[1, 2]'} : null}});
  await ui.click('plugins-content', {'.plugin-switch': {dataset: {index: '0'}}});
  assert.equal(ui.server.calls.some(call => call.method === 'POST'), false);
  assert.match(ui.content(), /role="alert">Options must be one JSON object/);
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
  const entry = {id: '2', type: 'plugin_applied', timestamp: 1, plugin: hostile, payload: {point: hostile, details: {note: hostile}, patches: [{original: hostile}]}};
  const ui = await open({
    routes: [agentsRoute([{agname: hostile, control_server: 'available'}]),
      stateRoute(stateOf({available: [plugin(hostile)]})), logsRoute({entries: [entry], next_before: null, plugins: [hostile]})],
    location: '?view=Logs',
  });
  const everything = ui.content() + ui.node('plugins-agent').innerHTML + ui.node('plugins-notice').innerHTML;
  assert.equal(everything.includes('<img'), false);
  assert.match(everything, /&lt;img src=x onerror=alert\(1\)&gt;/);
});

test('the log view lists rows, filters by plugin and pages to older rows', async () => {
  const first = {entries: [
    {id: '3', type: 'plugin_error', timestamp: 3, plugin: 'alpha', payload: {point: 'llm_egress', error: 'boom'}},
    {id: '2', type: 'plugin_applied', timestamp: 2, plugin: 'beta', payload: {point: 'tool_output', patch_count: 1, patches: [{original: 'o'}], details: {chars_before: 9}}},
  ], next_before: '2', plugins: ['alpha', 'beta']};
  const older = {entries: [{id: '1', type: 'plugin_added', timestamp: 1, plugin: 'beta', payload: {plugin_type: 'T'}}], next_before: null, plugins: ['alpha', 'beta']};
  const ui = await open({
    routes: [agentsRoute(), stateRoute(), {method: 'GET', match: url => /\/logs\?/.test(url), answer: ({url}) => ({status: 200, data: /before=2/.test(url) ? older : first})}],
    location: '?view=Logs',
  });
  let html = ui.content();
  assert.match(html, /log-entry error/);
  assert.match(html, /tool_output · 1 patch/);
  assert.match(html, /<strong>Patches<\/strong> \(1\)/);
  assert.match(html, /id="log-older"/);
  assert.match(html, /<option value="alpha">alpha<\/option><option value="beta">beta<\/option>/);
  await ui.click('plugins-content', {'#log-older': {}});
  html = ui.content();
  assert.equal([...html.matchAll(/<details class="log-entry/g)].length, 3);
  assert.doesNotMatch(html, /id="log-older"/);
  ui.node('plugins-content').handlers.change({target: {id: 'log-plugin', value: 'beta'}});
  await settle();
  const filtered = ui.server.calls.filter(call => /\/logs\?/.test(call.url)).at(-1);
  assert.match(filtered.url, /plugin=beta/);
  assert.match(ui.page.location.href, /plugin=beta/);
});

test('the view tabs switch between the plugins and their log', async () => {
  const ui = await open({routes: [agentsRoute(), stateRoute(), logsRoute()]});
  assert.match(ui.node('plugins-views').innerHTML, /data-view="Plugins" class="active"/);
  ui.node('plugins-views').handlers.click({target: {closest: () => ({dataset: {view: 'Logs'}})}});
  assert.match(ui.node('plugins-views').innerHTML, /data-view="Logs" class="active"/);
  assert.match(ui.content(), /log-toolbar/);
  assert.match(ui.page.location.href, /view=Logs/);
});
