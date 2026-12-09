/* Dependency-free DOM/event fixture for executing the shipped terminology controller.
 * This models the DOM APIs used by the page, not layout or browser accessibility.
 * The element tree comes from the actual template, rather than hand-written IDs.
 */
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const assert = require('node:assert/strict');
const codecPath = path.join(__dirname, '../../static/yaml-data.js');
new Function('module', fs.readFileSync(codecPath, 'utf8'))(undefined);
const yaml = globalThis.MetaClawYaml;

class Element {
  constructor(tag, attributes = {}, children = []) {
    this.tagName = tag.toUpperCase();
    this.attributes = {...attributes};
    this.dataset = {};
    for (const [name, value] of Object.entries(attributes)) {
      if (name.startsWith('data-')) this.dataset[name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase())] = value;
    }
    this.children = [];
    this.parentElement = null;
    this.listeners = {};
    this.style = {};
    this.hidden = 'hidden' in attributes;
    this.disabled = 'disabled' in attributes;
    this.checked = 'checked' in attributes;
    this._value = attributes.value;
    for (const child of children) this.appendChild(typeof child === 'string' ? new Text(child) : child);
    this.classList = {
      contains: name => this.className.split(/\s+/).includes(name),
      add: (...names) => { this.className = [...new Set([...this.className.split(/\s+/).filter(Boolean), ...names])].join(' '); },
      remove: (...names) => { this.className = this.className.split(/\s+/).filter(name => !names.includes(name)).join(' '); },
      toggle: (name, force) => { const add = force ?? !this.classList.contains(name); this.classList[add ? 'add' : 'remove'](name); return add; },
    };
  }
  get id() { return this.attributes.id || ''; }
  get className() { return this.attributes.class || ''; }
  set className(value) { this.attributes.class = value; }
  get value() {
    if (this._value !== undefined) return this._value;
    if (this.tagName === 'SELECT') return this.children.find(child => child.tagName === 'OPTION')?.value || '';
    return this.tagName === 'TEXTAREA' || this.tagName === 'OPTION' ? this.textContent : '';
  }
  set value(value) { this._value = String(value); }
  get textContent() { return this.children.map(child => child.textContent).join(''); }
  set textContent(value) { this.replaceChildren(new Text(String(value))); }
  get firstChild() { return this.children[0] || null; }
  get options() { return this.querySelectorAll('option'); }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  getAttribute(name) { return this.attributes[name] ?? null; }
  removeAttribute(name) { delete this.attributes[name]; }
  appendChild(child) { child.parentElement = this; this.children.push(child); return child; }
  append(...children) { for (const child of children) this.appendChild(typeof child === 'string' ? new Text(child) : child); }
  removeChild(child) { this.children.splice(this.children.indexOf(child), 1); child.parentElement = null; return child; }
  replaceChildren(...children) { for (const child of this.children) child.parentElement = null; this.children = []; this.append(...children); }
  matches(selector) {
    if (selector.includes(',')) return selector.split(',').some(part => this.matches(part.trim()));
    const parts = selector.trim().split(/\s+/);
    if (parts.length > 1) {
      if (!this.matches(parts.pop())) return false;
      return Boolean(this.parentElement?.closest(parts.join(' ')));
    }
    let simple = selector;
    if (simple.includes(':checked')) { if (!this.checked) return false; simple = simple.replace(':checked', ''); }
    const structural = simple.replace(/\[[^\]]*\]/g, '');
    const tag = structural.match(/^[a-z][\w-]*/i)?.[0];
    if (tag && this.tagName !== tag.toUpperCase()) return false;
    for (const [, name] of structural.matchAll(/\.([\w-]+)/g)) if (!this.classList.contains(name)) return false;
    const id = structural.match(/#([\w-]+)/)?.[1];
    if (id && this.id !== id) return false;
    for (const [, name, , wanted] of simple.matchAll(/\[([\w-]+)(?:=(["']?)(.*?)\2)?\]/g)) {
      const value = name.startsWith('data-') ? this.dataset[name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase())] : this.getAttribute(name);
      if (value === undefined || value === null || wanted !== undefined && String(value) !== wanted) return false;
    }
    return true;
  }
  closest(selector) { for (let node = this; node; node = node.parentElement) if (node.matches?.(selector)) return node; return null; }
  querySelectorAll(selector) {
    const output = [];
    for (const child of this.children) {
      if (child instanceof Element) { if (child.matches(selector)) output.push(child); output.push(...child.querySelectorAll(selector)); }
    }
    return output;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  contains(element) { return element === this || this.children.some(child => child.contains?.(element)); }
  addEventListener(name, listener) { (this.listeners[name] ||= []).push(listener); }
  dispatchEvent(event) {
    event.target ||= this;
    event.preventDefault ||= () => { event.defaultPrevented = true; };
    event.stopPropagation ||= () => { event.stopped = true; };
    for (let node = this; node; node = event.bubbles === false || event.stopped ? null : node.parentElement) {
      event.currentTarget = node;
      for (const listener of node.listeners?.[event.type] || []) listener.call(node, event);
    }
    return !event.defaultPrevented;
  }
  click() { if (!this.disabled) this.dispatchEvent({type: 'click'}); }
  focus() { this.focused = true; }
}

class Text {
  constructor(value) { this.textContent = value; this.parentElement = null; }
}

function inflate(node) { return typeof node === 'string' ? new Text(node) : new Element(node.tag, node.attrs, node.children.map(inflate)); }
const settle = async () => { for (let i = 0; i < 8; i++) await new Promise(resolve => setImmediate(resolve)); };
const response = (payload, status = 200) => ({ok: status >= 200 && status < 300, status, text: async () => yaml.serialize(payload)});
function deferred() { let resolve, reject; const promise = new Promise((yes, no) => { resolve = yes; reject = no; }); return {promise, resolve, reject}; }

function boot(tree, scriptPath, transport) {
  const document = inflate(tree);
  document.getElementById = id => document.querySelector(`#${id}`);
  document.createElement = tag => new Element(tag);
  const timers = new Map(), requests = [], copied = [];
  let timerId = 0;
  const context = {
    document, console, URL, URLSearchParams, AbortController, Blob, TextEncoder, TextDecoder,
    setTimeout: (callback, delay) => { timers.set(++timerId, {callback, delay}); return timerId; },
    clearTimeout: id => timers.delete(id),
    fetch: (url, options = {}) => {
      if (options.body) assert.equal(options.headers['Content-Type'], 'application/yaml');
      const request = {url: String(url), options, body: options.body ? yaml.parse(options.body) : null};
      requests.push(request);
      return transport(request, requests);
    },
    navigator: {clipboard: {writeText: async value => copied.push(value)}},
  };
  context.window = context;
  vm.createContext(context);
  vm.runInContext(fs.readFileSync(codecPath, 'utf8'), context, {filename: codecPath});
  vm.runInContext(fs.readFileSync(scriptPath, 'utf8'), context, {filename: scriptPath});
  const field = id => { const node = document.getElementById(id); if (!node) throw new Error(`Template is missing #${id}`); return node; };
  return {
    document, field, requests, copied,
    emit: (node, type, extra = {}) => node.dispatchEvent({type, ...extra}),
    input: (id, value, type = 'input') => { const node = field(id); node.value = value; node.dispatchEvent({type}); },
    mode: value => {
      const radios = document.querySelectorAll('input[name="mode"]');
      for (const radio of radios) radio.checked = radio.value === value;
      const selected = radios.find(radio => radio.checked);
      if (!selected) throw new Error(`No ${value} mode in template`);
      selected.dispatchEvent({type: 'change'});
    },
    tick: maxDelay => { for (const [id, timer] of timers) if (timer.delay <= maxDelay) { timers.delete(id); timer.callback(); } },
  };
}

module.exports = {boot, settle, response, deferred};
