if (typeof module === 'object' && module.exports) require('./yaml-data.js');
(function () {
  'use strict';

  const core = window.ResearchLibraryCore;
  const byId = id => document.getElementById(id);
  const facetLabels = {methods: 'Methods', hardware: 'Hardware', frequency_bands: 'Frequency bands', applications: 'Applications', venues: 'Venues', statuses: 'Publication status', priorities: 'Priority'};
  const flagLabels = {agentic: 'Agentic', usesLLM: 'Uses LLM', inverse_design: 'Inverse design', generative_design: 'Generative design', reinforcement_learning: 'Reinforcement learning', differentiable_em: 'Differentiable EM', topology_optimization: 'Topology optimization', bayesian_optimization: 'Bayesian optimization', evolutionary_optimization: 'Evolutionary optimization', physics_informed_ml: 'Physics-informed ML', neural_surrogate: 'Neural surrogate', metasurface: 'Metasurface', metamaterial: 'Metamaterial', antenna: 'Antenna', rf: 'RF', microwave: 'Microwave', mmwave: 'mmWave', sub_thz: 'Sub-THz', thz: 'THz', optical: 'Optical', sensing: 'Sensing', communication: 'Communication', beamforming: 'Beamforming', radar: 'Radar', imaging: 'Imaging', localization: 'Localization', security: 'Security', biomedical: 'Biomedical', wearable: 'Wearable', satellite: 'Satellite', cross_medium: 'Cross-medium', underwater: 'Underwater'};
  const sidebar = byId('researchSidebar');
  const mobile = window.matchMedia('(max-width: 850px)');
  const categoryControls = new Map();
  const facetControls = new Map();
  const branchControls = new Map();
  let model;
  let state;
  let drawerOpen = false;
  let focusBeforeDrawer;
  let inertedElements = [];
  let searchTimer;

  function element(tag, className, text) {
    const result = document.createElement(tag);
    if (className) result.className = className;
    if (text !== undefined) result.textContent = String(text ?? '');
    return result;
  }

  function list(value) {
    if (Array.isArray(value)) return value.filter(item => item !== null && item !== undefined && String(item).trim()).map(String);
    return value === null || value === undefined || value === '' ? [] : [String(value)];
  }

  function safeLink(item, className) {
    if (!item || !item.url) return null;
    try {
      const parsed = new URL(item.url);
      if (!['https:', 'http:'].includes(parsed.protocol) || parsed.username || parsed.password) return null;
      const link = element('a', className, item.label);
      link.href = parsed.href;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      return link;
    } catch (_) { return null; }
  }

  function changeState(patch, mode = 'push') {
    if (searchTimer && !Object.prototype.hasOwnProperty.call(patch, 'q')) patch = {q: byId('searchInput').value, ...patch};
    clearTimeout(searchTimer);
    searchTimer = undefined;
    state = core.normalizeState({...state, ...patch});
    const query = core.toQuery(state);
    const nextUrl = window.location.pathname + (query ? '?' + query : '') + window.location.hash;
    if (nextUrl !== window.location.pathname + window.location.search + window.location.hash) {
      window.history[mode === 'replace' ? 'replaceState' : 'pushState'](null, '', nextUrl);
    }
    render();
  }

  function toggleSelection(field, value, checked) {
    const selected = new Set(state[field] || []);
    if (checked) selected.add(value); else selected.delete(value);
    changeState({[field]: [...selected], page: 1});
  }

  function setBranchExpanded(key, open) {
    const branch = branchControls.get(key);
    if (!branch) return;
    branch.children.hidden = !open;
    branch.toggle.setAttribute('aria-expanded', String(open));
    branch.toggle.setAttribute('aria-label', (open ? 'Collapse ' : 'Expand ') + branch.label);
    branch.toggle.textContent = open ? '▾' : '▸';
  }

  function expandSelectedPaths() {
    for (const selected of state.categories || []) {
      const path = selected.split(' > ');
      for (let length = 1; length <= path.length; length += 1) setBranchExpanded(path.slice(0, length).join(' > '), true);
    }
  }

  function buildCategories(nodes) {
    const ul = element('ul', 'category-list');
    for (const node of nodes) {
      const li = element('li', 'category-node');
      const row = element('div', 'category-row');
      const label = element('label', 'category-option');
      const checkbox = element('input');
      checkbox.type = 'checkbox';
      checkbox.value = node.key;
      checkbox.setAttribute('aria-label', 'Category: ' + node.path.join(' > '));
      checkbox.setAttribute('aria-description', (model.counts[node.key] || 0) + ' papers, including descendants');
      checkbox.addEventListener('change', () => toggleSelection('categories', node.key, checkbox.checked));
      label.append(checkbox, element('span', 'category-label', node.label), element('span', 'category-count', model.counts[node.key] || 0));
      if (node.children.length) {
        const toggle = element('button', 'category-expand', '▸');
        toggle.type = 'button';
        const children = buildCategories(node.children);
        const childId = 'research-branch-' + branchControls.size;
        children.id = childId;
        children.hidden = true;
        toggle.setAttribute('aria-controls', childId);
        toggle.setAttribute('aria-expanded', 'false');
        toggle.setAttribute('aria-label', 'Expand ' + node.label);
        branchControls.set(node.key, {toggle, children, label: node.label});
        toggle.addEventListener('click', () => setBranchExpanded(node.key, children.hidden));
        row.append(toggle, label);
        li.append(row, children);
      } else {
        row.append(element('span', 'category-spacer'), label);
        li.append(row);
      }
      categoryControls.set(node.key, {checkbox, row});
      ul.append(li);
    }
    return ul;
  }

  function buildFacets() {
    const fragment = document.createDocumentFragment();
    for (const [field, label] of Object.entries(facetLabels)) {
      const options = model.facets[field] || [];
      if (!options.length) continue;
      const details = element('details', 'facet-group');
      const summary = element('summary', '', label + ' ');
      const selectedCount = element('span', 'facet-selected');
      summary.append(selectedCount);
      const optionsElement = element('div', 'facet-options');
      const checkboxes = new Map();
      for (const value of options) {
        const option = element('label', 'facet-option');
        const checkbox = element('input');
        checkbox.type = 'checkbox';
        checkbox.value = value;
        checkbox.setAttribute('aria-label', label + ': ' + value);
        checkbox.addEventListener('change', () => toggleSelection(field, value, checkbox.checked));
        option.append(checkbox, element('span', '', value));
        optionsElement.append(option);
        checkboxes.set(value, checkbox);
      }
      details.append(summary, optionsElement);
      facetControls.set(field, {details, selectedCount, checkboxes});
      fragment.append(details);
    }
    byId('facetFilters').replaceChildren(fragment);
  }

  function updateControls() {
    const fields = {searchInput: 'q', yearMin: 'yearMin', yearMax: 'yearMax', sortOrder: 'sort', pageSize: 'pageSize'};
    for (const [id, field] of Object.entries(fields)) {
      const input = byId(id);
      if (id === 'searchInput' && document.activeElement === input) continue;
      if (String(input.value) !== String(state[field] ?? '')) input.value = state[field] ?? '';
    }
    for (const [key, {checkbox, row}] of categoryControls) {
      checkbox.checked = (state.categories || []).includes(key);
      row.classList.toggle('selected', checkbox.checked);
    }
    byId('allPapers').setAttribute('aria-pressed', String(!state.categories.length));
    for (const [field, controls] of facetControls) {
      const selected = state[field] || [];
      controls.selectedCount.textContent = selected.length ? '(' + selected.length + ' selected)' : '';
      for (const [value, checkbox] of controls.checkboxes) checkbox.checked = selected.includes(value);
    }
  }

  function renderActiveFilters() {
    const fragment = document.createDocumentFragment();
    function chip(label, action) {
      const button = element('button', 'filter-chip');
      button.type = 'button';
      button.setAttribute('aria-label', 'Remove filter: ' + label);
      button.append(element('span', '', label));
      const close = element('span', '', '×');
      close.setAttribute('aria-hidden', 'true');
      button.append(close);
      button.addEventListener('click', action);
      fragment.append(button);
    }
    if (state.q) chip('Search: ' + state.q, () => changeState({q: '', page: 1}));
    for (const value of state.categories) chip('Category: ' + value, () => toggleSelection('categories', value, false));
    for (const [field, label] of Object.entries(facetLabels)) for (const value of state[field] || []) chip(label + ': ' + value, () => toggleSelection(field, value, false));
    if (state.yearMin) chip('From year: ' + state.yearMin, () => changeState({yearMin: '', page: 1}));
    if (state.yearMax) chip('To year: ' + state.yearMax, () => changeState({yearMax: '', page: 1}));
    byId('activeFilters').replaceChildren(fragment);
  }

  function metadataRow(metadata, label, value, asList = false) {
    if (value === undefined || value === '' || (Array.isArray(value) && !value.length)) return;
    const dd = element('dd');
    if (asList && Array.isArray(value)) {
      const ul = element('ul', 'metadata-list');
      for (const item of value) ul.append(element('li', '', item));
      dd.append(ul);
    } else dd.textContent = value === null ? 'Unknown' : Array.isArray(value) ? value.join('; ') : String(value);
    metadata.append(element('dt', '', label), dd);
  }

  function renderRelatedVersions(metadata, raw) {
    if (!Array.isArray(raw.related_records) || !raw.related_records.length) return;
    const relatedList = element('ul', 'metadata-list');
    const shown = new Set();
    for (const relation of raw.related_records) {
      const counterpart = model.papers.find(paper => String(paper.id) === String(relation.id));
      if (!counterpart || shown.has(counterpart.id) || counterpart.id === raw.id) continue;
      shown.add(counterpart.id);
      const related = core.normalizePaper(counterpart);
      const item = element('li');
      item.append(document.createTextNode('Possible related version: '));
      const source = related.links.find(link => !/scholar/i.test(link.label));
      item.append(safeLink(source ? {...source, label: related.title} : null) || element('span', '', related.title));
      const description = [related.status, related.venue].filter(Boolean).join(' · ');
      if (description) item.append(document.createTextNode(' — ' + description));
      relatedList.append(item);
    }
    if (relatedList.childElementCount) {
      const value = element('dd');
      value.append(relatedList);
      metadata.append(element('dt', '', 'Related versions'), value);
    }
  }

  function renderPaper(raw) {
    const paper = core.normalizePaper(raw);
    const card = element('article', 'paper-card');
    card.dataset.paperId = String(paper.id);
    const heading = element('div', 'paper-heading');
    const title = element('h3', 'paper-title');
    const links = Array.isArray(paper.links) ? paper.links : [];
    const primaryLink = links.find(link => !/scholar/i.test(link.label));
    title.append(safeLink(primaryLink ? {...primaryLink, label: paper.title} : null) || element('span', '', paper.title));
    heading.append(title, element('span', 'paper-year', paper.year || 'Year unknown'));
    const authors = raw.authors_display || (Array.isArray(paper.authors) ? paper.authors.join('; ') : paper.authors) || '';
    card.append(heading);
    if (authors) card.append(element('p', 'paper-authors', authors));
    const publication = element('div', 'publication-meta');
    publication.append(element('span', 'paper-venue', paper.venue || 'Venue unknown'));
    if (paper.status) publication.append(element('span', 'publication-status', paper.status));
    if (paper.priority) publication.append(element('span', 'paper-priority', paper.priority));
    card.append(publication);
    const chips = [...new Set([...list(raw.subtopic), ...list(paper.chips)])];
    if (chips.length) {
      const tags = element('div', 'paper-chips');
      for (const chip of chips.slice(0, 6)) tags.append(element('span', 'topic-chip', chip));
      card.append(tags);
    }
    if (links.length) {
      const linksElement = element('div', 'paper-links');
      for (const item of links) {
        const link = safeLink(item);
        if (link) linksElement.append(link);
      }
      card.append(linksElement);
    }
    const details = element('details', 'paper-details');
    details.append(element('summary', '', chips.length > 6 ? 'More details and ' + (chips.length - 6) + ' more topics' : 'Paper details'));
    const metadata = element('dl', 'paper-metadata');
    metadataRow(metadata, 'Categories', raw.taxonomy);
    metadataRow(metadata, 'Category paths', raw.hierarchy_paths, true);
    metadataRow(metadata, 'Topics', [...new Set([...list(raw.subcategories), ...list(raw.tags)])]);
    metadataRow(metadata, 'Additional topic', raw.subtopic);
    metadataRow(metadata, 'Methods', raw.methods);
    metadataRow(metadata, 'Hardware', raw.hardware);
    metadataRow(metadata, 'Frequency bands', raw.frequency_bands);
    metadataRow(metadata, 'Applications', raw.applications);
    metadataRow(metadata, 'Primary category', raw.primary_category);
    metadataRow(metadata, 'Publication status', paper.status || null);
    metadataRow(metadata, 'Priority', paper.priority || null);
    if (Object.prototype.hasOwnProperty.call(raw, 'authors_complete')) metadataRow(metadata, 'Author list', raw.authors_complete === null ? 'Completeness unknown' : raw.authors_complete ? 'Complete as supplied' : 'Abbreviated as supplied');
    metadataRow(metadata, 'DOI', raw.doi);
    metadataRow(metadata, 'arXiv ID', raw.arxiv_id);
    metadataRow(metadata, 'Summary', raw.abstract || raw.summary);
    metadataRow(metadata, 'Notes', raw.notes);
    if (raw.annotations) metadataRow(metadata, 'Annotations', typeof raw.annotations === 'object' ? globalThis.MetaClawYaml.serialize(raw.annotations, null, 2) : raw.annotations);
    metadataRow(metadata, 'Source reference', raw.source_reference);
    renderRelatedVersions(metadata, raw);
    if (chips.length > 6) metadataRow(metadata, 'All topic chips', chips);
    const flags = Object.entries(flagLabels).filter(([field]) => Object.prototype.hasOwnProperty.call(raw, field)).map(([field, label]) => label + ': ' + (raw[field] === null || raw[field] === undefined ? 'Unknown' : raw[field] === true ? 'Yes' : raw[field] === false ? 'No' : String(raw[field])));
    metadataRow(metadata, 'Topic flags', flags, true);
    details.append(metadata);
    card.append(details);
    return card;
  }

  function renderPagination(result) {
    const fragment = document.createDocumentFragment();
    if (result.total) {
      function pageButton(label, page, disabled, current = false) {
        const button = element('button', 'page-button', label);
        button.type = 'button';
        button.disabled = disabled;
        if (current) button.setAttribute('aria-current', 'page');
        button.setAttribute('aria-label', typeof label === 'number' ? 'Page ' + label : label + ' page');
        button.addEventListener('click', () => {
          changeState({page});
          byId('researchResults').scrollIntoView({block: 'start'});
        });
        fragment.append(button);
      }
      pageButton('Previous', result.page - 1, result.page <= 1);
      const visiblePages = [...new Set([1, result.totalPages, result.page - 1, result.page, result.page + 1].filter(page => page >= 1 && page <= result.totalPages))].sort((a, b) => a - b);
      let previous = 0;
      for (const page of visiblePages) {
        if (previous && page - previous > 1) fragment.append(element('span', 'page-gap', '…'));
        pageButton(page, page, false, page === result.page);
        previous = page;
      }
      pageButton('Next', result.page + 1, result.page >= result.totalPages);
      fragment.append(element('span', 'page-summary', 'Page ' + result.page + ' of ' + result.totalPages));
    }
    byId('pagination').replaceChildren(fragment);
  }

  function render() {
    if (!model) return;
    const result = core.query(model, state);
    if (state.page !== result.page) {
      state.page = result.page;
      const query = core.toQuery(state);
      window.history.replaceState(null, '', window.location.pathname + (query ? '?' + query : '') + window.location.hash);
    }
    updateControls();
    renderActiveFilters();
    const first = result.total ? (result.page - 1) * state.pageSize + 1 : 0;
    const last = Math.min(result.page * state.pageSize, result.total);
    if (result.total) byId('resultCount').textContent = first + '–' + last + ' of ' + result.total + ' papers';
    else byId('resultCount').replaceChildren(String.fromCharCode(160), element('span', 'sr-only', '0 papers'));
    byId('applyNavigation').textContent = 'Show ' + result.total + ' papers';
    const fragment = document.createDocumentFragment();
    if (!result.papers.length) {
      const empty = element('div', 'empty-state');
      empty.append(element('h3', '', 'No matching papers'), element('p', '', 'Try a different search or remove one of the filters.'));
      const reset = element('button', 'empty-reset', 'Clear all filters');
      reset.type = 'button';
      reset.addEventListener('click', () => changeState(core.defaultState()));
      empty.append(reset);
      fragment.append(empty);
    } else for (const paper of result.papers) fragment.append(renderPaper(paper));
    byId('paperList').replaceChildren(fragment);
    byId('paperList').setAttribute('aria-busy', 'false');
    renderPagination(result);
  }

  function setDrawer(open) {
    open = Boolean(open && mobile.matches);
    if (open === drawerOpen) return;
    drawerOpen = open;
    sidebar.classList.toggle('drawer-open', open);
    byId('drawerBackdrop').hidden = !open;
    byId('openNavigation').setAttribute('aria-expanded', String(open));
    document.body.classList.toggle('research-drawer-open', open);
    if (open) {
      focusBeforeDrawer = document.activeElement;
      sidebar.setAttribute('role', 'dialog');
      sidebar.setAttribute('aria-modal', 'true');
      sidebar.setAttribute('aria-labelledby', 'navigationTitle');
      inertedElements = [byId('mcnav-root'), document.querySelector('.topbar'), document.querySelector('.stats-bar'), byId('researchResults')].filter(item => item && !item.inert);
      for (const item of inertedElements) item.inert = true;
      byId('closeNavigation').focus();
    } else {
      sidebar.removeAttribute('role');
      sidebar.removeAttribute('aria-modal');
      sidebar.removeAttribute('aria-labelledby');
      for (const item of inertedElements) item.inert = false;
      inertedElements = [];
      if (focusBeforeDrawer && focusBeforeDrawer.isConnected) focusBeforeDrawer.focus();
    }
  }

  function wireEvents() {
    byId('paperSearch').addEventListener('submit', event => {
      event.preventDefault();
      changeState({q: byId('searchInput').value, page: 1});
    });
    byId('searchInput').addEventListener('input', () => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => changeState({q: byId('searchInput').value, page: 1}, 'replace'), 150);
    });
    for (const field of ['yearMin', 'yearMax']) byId(field).addEventListener('change', () => changeState({[field]: byId(field).value, page: 1}));
    byId('sortOrder').addEventListener('change', () => changeState({sort: byId('sortOrder').value, page: 1}));
    byId('pageSize').addEventListener('change', () => changeState({pageSize: Number(byId('pageSize').value), page: 1}));
    byId('allPapers').addEventListener('click', () => changeState({categories: [], page: 1}));
    byId('clearFilters').addEventListener('click', () => changeState(core.defaultState()));
    byId('openNavigation').addEventListener('click', () => setDrawer(true));
    for (const id of ['closeNavigation', 'drawerBackdrop', 'applyNavigation']) byId(id).addEventListener('click', () => setDrawer(false));
    mobile.addEventListener('change', () => { if (!mobile.matches) setDrawer(false); });
    document.addEventListener('keydown', event => {
      if (!drawerOpen) return;
      if (event.key === 'Escape') { event.preventDefault(); setDrawer(false); return; }
      if (event.key !== 'Tab') return;
      const focusable = [...sidebar.querySelectorAll('a[href],button:not(:disabled),input:not(:disabled),select:not(:disabled),summary,[tabindex="0"]')].filter(item => item.getClientRects().length > 0);
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
      else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
    });
    window.addEventListener('popstate', () => {
      clearTimeout(searchTimer);
      state = core.fromQuery(window.location.search);
      expandSelectedPaths();
      for (const [field, controls] of facetControls) if ((state[field] || []).length) controls.details.open = true;
      render();
    });
  }

  async function loadData() {
    let loadTimeout;
    try {
      if (!core) throw new Error('The paper library script is unavailable.');
      const controller = new AbortController();
      loadTimeout = setTimeout(() => controller.abort(), 10000);
      const response = await fetch('/static/research-titles.yaml', {cache: 'no-cache', signal: controller.signal});
      if (!response.ok) throw new Error('HTTP ' + response.status);
      const catalog = globalThis.MetaClawYaml.parse(await response.text());
      if (catalog.schema_version !== 1 || !Array.isArray(catalog.papers)) throw new Error('Invalid bibliography format.');
      model = core.createModel(catalog);
      state = core.fromQuery(window.location.search);
      byId('statTotal').textContent = model.papers.length;
      byId('allPapersCount').textContent = model.papers.length;
      byId('statTopicCount').textContent = Object.keys(model.counts).length;
      const years = model.papers.map(paper => Number(paper.year)).filter(year => Number.isInteger(year) && year > 0);
      byId('statYearRange').textContent = years.length ? Math.min(...years) + '–' + Math.max(...years) : 'Unknown';
      byId('categoryTree').replaceChildren(buildCategories(model.tree));
      buildFacets();
      expandSelectedPaths();
      for (const [field, controls] of facetControls) if ((state[field] || []).length) controls.details.open = true;
      wireEvents();
      render();
    } catch (error) {
      byId('statTotal').textContent = 'Unavailable';
      byId('resultCount').textContent = 'The bibliography could not be loaded.';
      const message = element('div', 'empty-state load-error');
      const reason = error.name === 'AbortError' ? 'Loading took too long. Check the connection and retry.' : error.message;
      message.append(element('h3', '', 'Paper library unavailable'), element('p', '', reason));
      const retry = element('button', 'empty-reset', 'Retry');
      retry.type = 'button';
      retry.addEventListener('click', () => window.location.reload());
      message.append(retry);
      byId('paperList').replaceChildren(message);
      byId('paperList').setAttribute('aria-busy', 'false');
    } finally {
      clearTimeout(loadTimeout);
    }
  }

  loadData();
}());
