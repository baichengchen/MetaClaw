/* Pure paper-library hierarchy, filtering and URL state. No network or DOM access. */
(function (root, factory) {
  const api = Object.freeze(factory());
  if (typeof module === 'object' && module.exports) module.exports = api;
  root.ResearchLibraryCore = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';
  const facets = ['methods', 'hardware', 'frequency_bands', 'applications', 'venues', 'statuses', 'priorities'];
  const params = { categories: 'category', methods: 'method', hardware: 'hardware', frequency_bands: 'frequency', applications: 'application', venues: 'venue', statuses: 'status', priorities: 'priority' };
  const strings = value => [...new Set((Array.isArray(value) ? value : []).filter(v => typeof v === 'string' && v.trim()).map(v => v.trim()))];
  const text = value => typeof value === 'string' ? value.trim() : '';
  const sorted = values => [...new Set(values.filter(Boolean))].sort((a, b) => a.localeCompare(b));
  const segments = value => typeof value === 'string' ? value.split(' > ').map(s => s.trim()).filter(Boolean) : [];
  const keyOf = path => path.join(' > ');
  const startsWithPath = (path, parent) => parent.length <= path.length && parent.every((part, i) => part === path[i]);

  function buildTree(taxonomy) {
    const hierarchy = taxonomy?.hierarchy || {};
    function node(label, descendants, parent) {
      const path = [...parent, label];
      return { key: keyOf(path), path, label, children: children(descendants, path) };
    }
    function children(value, parent) {
      if (Array.isArray(value)) return value.flatMap(item => typeof item === 'string' ? [node(item, [], parent)] : children(item, parent));
      if (value && typeof value === 'object') return Object.entries(value).map(([label, descendants]) => node(label, descendants, parent));
      return [];
    }
    const roots = sorted([...Object.keys(hierarchy), ...strings(taxonomy?.top_level)]);
    const ordered = [...strings(taxonomy?.top_level), ...roots.filter(k => !strings(taxonomy?.top_level).includes(k))];
    return ordered.map(label => node(label, hierarchy[label], []));
  }

  function safeUrl(value) {
    try { const url = new URL(value); return ['https:', 'http:'].includes(url.protocol) && !url.username && !url.password ? url.href : null; }
    catch { return null; }
  }
  function normalizePaper(paper) {
    const authors = text(paper.authors_display) || strings(paper.authors).join('; ') || text(paper.authors) || text(paper.imported_metadata?.authors);
    const status = text(paper.status) || text(paper.publication_status);
    const links = [];
    function link(label, url) { const safe = safeUrl(url); if (safe && !links.some(l => l.url === safe)) links.push({ label, url: safe }); }
    const urlLabels = { doi: 'DOI', preprint: 'Preprint', publisher_reference: 'Publisher reference', source_listing: 'Source listing' };
    const doi = text(paper.doi).replace(/^https?:\/\/(?:dx\.)?doi\.org\//i, '').replace(/^doi\s*:\s*/i, '').trim();
    if (/^10\.\d{4,9}\//.test(doi)) link('DOI', 'https://doi.org/' + doi);
    link(urlLabels[paper.url_type] || 'Paper', paper.url);
    link('Source', paper.source_url);
    strings(paper.sources).forEach(url => link('Source', url));
    link('Scholar search', paper.scholar_url);
    const chips = strings([...(paper.taxonomy || []), ...(paper.methods || []), ...(paper.hardware || []), ...(paper.frequency_bands || []), ...(paper.applications || [])]);
    return {
      id: String(paper.id), title: text(paper.title) || 'Untitled', authors,
      year: Number.isInteger(paper.year) ? paper.year : null,
      venue: text(paper.venue) || text(paper.venue_full) || text(paper.conf),
      status: status ? status.charAt(0).toUpperCase() + status.slice(1) : '',
      priority: text(paper.metaHzPriority) || text(paper.priority), links, chips,
    };
  }
  function paperPaths(paper) {
    const paths = strings(paper.hierarchy_paths).map(segments);
    for (const label of strings(paper.taxonomy)) paths.push([label]);
    return [...new Map(paths.filter(p => p.length).map(p => [keyOf(p), p])).values()];
  }
  function categoryMatch(paper, category) {
    const path = segments(category);
    return path.length > 0 && paperPaths(paper).some(p => startsWithPath(p, path));
  }
  function fieldValues(paper, field) {
    const view = normalizePaper(paper);
    if (field === 'venues') return view.venue ? [view.venue] : [];
    if (field === 'statuses') return view.status ? [view.status] : [];
    if (field === 'priorities') return view.priority ? [view.priority] : [];
    return strings(paper[field]);
  }
  function createModel(catalog) {
    if (!catalog || !Array.isArray(catalog.papers)) throw new Error('The paper library has an invalid data format.');
    const byId = new Map();
    for (const paper of catalog.papers) {
      if (!paper || !text(paper.id)) throw new Error('A paper is missing its identifier.');
      if (!byId.has(paper.id)) byId.set(paper.id, paper);
    }
    const papers = [...byId.values()];
    const tree = buildTree(catalog.navigation || {});
    const nodes = [];
    const visit = node => { nodes.push(node); node.children.forEach(visit); };
    tree.forEach(visit);
    const counts = Object.fromEntries(nodes.map(node => [node.key, papers.filter(p => categoryMatch(p, node.key)).length]));
    const known = new Set(nodes.map(n => n.key));
    const unmapped = [];
    for (const paper of papers) for (const path of paperPaths(paper)) if (!known.has(keyOf(path))) unmapped.push({ id: paper.id, path: keyOf(path) });
    return { papers, tree, nodes, counts, unmapped, facets: Object.fromEntries(facets.map(f => [f, sorted(papers.flatMap(p => fieldValues(p, f)))])) };
  }
  function defaultState() {
    return { q: '', categories: [], methods: [], hardware: [], frequency_bands: [], applications: [], venues: [], statuses: [], priorities: [], yearMin: '', yearMax: '', sort: 'newest', page: 1, pageSize: 20 };
  }
  function normalizeState(value = {}) {
    const state = { ...defaultState(), ...value };
    for (const field of Object.keys(params)) state[field] = strings(state[field]);
    state.q = text(state.q);
    const year = v => /^\d{1,4}$/.test(String(v)) ? String(Number(v)) : '';
    state.yearMin = year(state.yearMin); state.yearMax = year(state.yearMax);
    state.sort = ['newest', 'oldest', 'title'].includes(state.sort) ? state.sort : 'newest';
    state.page = Number.isSafeInteger(Number(state.page)) && Number(state.page) > 0 ? Number(state.page) : 1;
    state.pageSize = [10, 20, 50, 100].includes(Number(state.pageSize)) ? Number(state.pageSize) : 20;
    return state;
  }
  function searchText(paper) {
    const view = normalizePaper(paper);
    return [paper.title, view.authors, ...strings(paper.authors), paper.imported_metadata?.authors,
      view.venue, paper.venue_full, paper.conf, paper.doi, paper.arxiv_id, paper.summary, paper.abstract,
      ...strings(paper.taxonomy), ...strings(paper.hierarchy_paths), ...strings(paper.subcategories), ...strings(paper.tags),
      ...strings(paper.aliases), ...strings(paper.methods), ...strings(paper.hardware), ...strings(paper.frequency_bands),
      ...strings(paper.applications), paper.imported_metadata?.domain, paper.imported_metadata?.design_paradigm,
    ].filter(Boolean).join(' ').normalize('NFKC').toLocaleLowerCase();
  }
  function query(model, value) {
    const state = normalizeState(value);
    const needle = state.q.normalize('NFKC').toLocaleLowerCase();
    const selected = model.papers.filter(paper => {
      if (needle && !searchText(paper).includes(needle)) return false;
      if (state.categories.length && !state.categories.some(cat => categoryMatch(paper, cat))) return false;
      if (!facets.every(f => !state[f].length || state[f].some(v => fieldValues(paper, f).includes(v)))) return false;
      if ((state.yearMin || state.yearMax) && !Number.isInteger(paper.year)) return false;
      if (state.yearMin && paper.year < Number(state.yearMin)) return false;
      if (state.yearMax && paper.year > Number(state.yearMax)) return false;
      return true;
    });
    selected.sort((a, b) => {
      if (state.sort !== 'title') {
        const ay = Number.isInteger(a.year) ? a.year : null, by = Number.isInteger(b.year) ? b.year : null;
        if (ay === null && by !== null) return 1;
        if (by === null && ay !== null) return -1;
        if (ay !== by) return state.sort === 'oldest' ? ay - by : by - ay;
      }
      return String(a.title || '').localeCompare(String(b.title || '')) || String(a.id).localeCompare(String(b.id));
    });
    const totalPages = Math.max(1, Math.ceil(selected.length / state.pageSize));
    const page = Math.min(state.page, totalPages);
    return { papers: selected.slice((page - 1) * state.pageSize, page * state.pageSize), total: selected.length, totalPages, page };
  }
  function fromQuery(search) {
    const url = new URLSearchParams(search); const state = defaultState();
    for (const [field, name] of Object.entries(params)) state[field] = url.getAll(name);
    for (const [field, name] of Object.entries({ q: 'q', yearMin: 'from', yearMax: 'to', sort: 'sort', page: 'page', pageSize: 'size' })) if (url.has(name)) state[field] = url.get(name);
    return normalizeState(state);
  }
  function toQuery(value) {
    const state = normalizeState(value); const url = new URLSearchParams();
    if (state.q) url.set('q', state.q);
    for (const [field, name] of Object.entries(params)) state[field].forEach(v => url.append(name, v));
    if (state.yearMin) url.set('from', state.yearMin);
    if (state.yearMax) url.set('to', state.yearMax);
    if (state.sort !== 'newest') url.set('sort', state.sort);
    if (state.page !== 1) url.set('page', String(state.page));
    if (state.pageSize !== 20) url.set('size', String(state.pageSize));
    return url.toString();
  }
  return { buildTree, categoryMatch, createModel, normalizePaper, defaultState, query, fromQuery, toQuery, normalizeState };
});
