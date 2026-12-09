if (typeof module === 'object' && module.exports) require('./yaml-data.js');
(function installTerminologyLibrary() {
  "use strict";

  const root = document.querySelector(".tl-shell");
  if (!root) return;
  const API = {
    catalog: root.dataset.apiCatalog,
    search: root.dataset.apiSearch,
    verify: root.dataset.apiVerify,
    translate: root.dataset.apiTranslate,
  };
  const state = { catalog: null, concepts: [], conceptById: new Map(), mappings: [], selected: "", result: null, requestId: 0, pending: null };
  const $ = (id) => document.getElementById(id);
  const make = (tag, text, className) => {
    const element = document.createElement(tag);
    if (text !== undefined && text !== null) element.textContent = String(text);
    if (className) element.className = className;
    return element;
  };
  const append = (parent, ...children) => children.forEach((child) => child && parent.appendChild(child));
  async function requestJson(url, options = {}) {
    const { timeoutMs = 15000, signal, ...fetchOptions } = options;
    const controller = new AbortController();
    const abort = () => controller.abort();
    if (signal) {
      signal.addEventListener("abort", abort, { once: true });
      if (signal.aborted) abort();
    }
    const timeout = setTimeout(abort, timeoutMs);
    try {
      const response = await fetch(url, { ...fetchOptions, signal: controller.signal });
      let payload = null;
      try { payload = globalThis.MetaClawYaml.parse(await response.text()); } catch (_) { payload = { success: false, error: "The runtime returned invalid YAML." }; }
      if (!payload || typeof payload !== "object" || Array.isArray(payload)) payload = { success: false, error: "The runtime returned an invalid response." };
      return { httpOk: response.ok, status: response.status, payload: payload || {} };
    } catch (error) {
      if (error && error.name === "AbortError" && !(signal && signal.aborted)) throw new Error(`The runtime did not respond within ${timeoutMs / 1000} seconds. Try again.`);
      throw error;
    } finally {
      clearTimeout(timeout);
      if (signal) signal.removeEventListener("abort", abort);
    }
  }

  function flatten(nodes, parentLabel) {
    const output = [];
    for (const node of nodes || []) {
      const item = Object.assign({}, node, { parentLabel: parentLabel || "" });
      output.push(item);
      output.push(...flatten(node.children, node.label || node.id));
    }
    return output;
  }

  function clear(element) { while (element.firstChild) element.removeChild(element.firstChild); }
  function pill(text, className) { return make("span", text, `tl-pill${className ? ` ${className}` : ""}`); }
  function link(url) {
    try {
      const parsed = new URL(url);
      if (!["https:", "http:"].includes(parsed.protocol)) return make("span", "Reference URL unavailable");
      const a = make("a", url); a.href = parsed.href; a.target = "_blank"; a.rel = "noreferrer noopener"; return a;
    } catch (_) { return make("span", "Reference URL unavailable"); }
  }

  function setCatalogStatus(text, className) {
    const node = $("catalogStatus"); node.textContent = text; node.className = className || "";
  }

  function buildVocabularyChoices() {
    const choices = [{ id: "canonical", name: "MetaClaw canonical" }].concat(state.catalog.solvers || []);
    for (const id of ["source", "target"]) {
      const select = $(id), previous = select.value; clear(select);
      for (const item of choices) {
        const option = make("option", item.id === "canonical" ? item.name : `${item.name || item.id} (${item.id})`);
        option.value = item.id; select.appendChild(option);
      }
      select.value = choices.some((item) => item.id === previous) ? previous : (id === "source" ? "hfss" : "comsol");
      if (!select.value) select.value = "canonical";
    }
    $("translationFields").disabled = false;
    $("versionHint").textContent = "Product/API versions are checked against the registry when supplied.";
    const datalist = $("termSuggestions"); clear(datalist);
    state.concepts.filter((item) => item.kind !== "group").slice(0, 80).forEach((item) => {
      const option = make("option"); option.value = item.id; option.label = item.label; datalist.appendChild(option);
    });
  }

  function populateFilters() {
    const previousCategory = $("category").value, previousVocabulary = $("vocabularyFilter").value;
    clear($("category")); clear($("vocabularyFilter"));
    const all = make("option", "All categories"); all.value = ""; $("category").appendChild(all);
    const categories = new Map();
    for (const concept of state.concepts) {
      if (concept.kind === "group") continue;
      const category = concept.parentLabel || "Other";
      categories.set(category, category);
    }
    for (const [value, label] of [...categories].sort((a, b) => a[1].localeCompare(b[1]))) {
      const option = make("option", label); option.value = value; $("category").appendChild(option);
    }
    $("category").disabled = false; $("vocabularyFilter").disabled = false;
    const vocab = make("option", "All vocabularies"); vocab.value = ""; $("vocabularyFilter").appendChild(vocab);
    for (const solver of state.catalog.solvers || []) { const option = make("option", solver.name || solver.id); option.value = solver.id; $("vocabularyFilter").appendChild(option); }
    $("category").value = categories.has(previousCategory) ? previousCategory : "";
    $("vocabularyFilter").value = state.catalog.solvers.some((solver) => solver.id === previousVocabulary) ? previousVocabulary : "";
  }

  function mappingRows(conceptId, vocabulary) {
    return state.mappings.filter((item) => item.canonical === conceptId && (!vocabulary || item.source === vocabulary));
  }

  function renderConceptDetail(concept) {
    const detail = $("conceptDetail"); clear(detail);
    if (!concept) {
      const empty = make("div", undefined, "tl-empty");
      append(empty, make("h2", "No matching concepts"), make("p", "Try another term or clear the category and vocabulary filters."));
      append(detail, empty); return;
    }
    const heading = make("h2", concept.label || concept.id);
    const crumb = make("p", `${concept.parentLabel || "Canonical concept"}  ·  ${concept.kind || "term"}`, "tl-breadcrumb");
    const id = make("p", concept.id, "tl-code");
    const description = make("p", concept.description || "This concept is part of the canonical vocabulary. Review each solver mapping for scope and equivalence before using it in a model.", "tl-description");
    const badges = make("div", undefined, "tl-pills"); append(badges, pill(concept.kind || "term"));
    for (const alias of (concept.aliases || []).slice(0, 8)) append(badges, pill(alias));
    append(detail, crumb, heading, id, description, badges);
    if (concept.replaced_by) { const note = make("p", undefined, "tl-result-notes"); append(note, make("strong", "Superseded by: "), make("span", concept.replaced_by)); append(detail, note); }
    const sources = concept.source_urls || [];
    const maps = mappingRows(concept.id, "");
    const section = make("section", undefined, "tl-detail-section"); append(section, make("h3", "Solver vocabulary"));
    if (!maps.length) append(section, make("p", "No native mapping is registered for this concept. It remains a canonical reference and cannot be treated as a solver adapter capability.", "tl-small"));
    else {
      const wrap = make("div", undefined, "tl-table-wrap"), table = make("table"), head = make("thead"), body = make("tbody"), row = make("tr");
      ["Vocabulary", "Native term / API path", "Meaning in this mapping", "Scope and conditions"].forEach((label) => row.appendChild(make("th", label))); head.appendChild(row); table.append(head, body);
      for (const item of maps.sort((a, b) => String(a.source).localeCompare(String(b.source)))) {
        const tr = make("tr"), vocab = make("td"), native = make("td"), meaning = make("td"), scope = make("td");
        append(vocab, make("strong", item.sourceName || item.source)); append(native, make("strong", item.native || "—"));
        if (item.native_path) append(native, make("p", item.native_path, "tl-code"));
        append(meaning, make("span", item.equivalence || "exact"));
        if (item.notes) append(meaning, make("p", item.notes));
        append(scope, make("span", item.scope || item.kind || "general"));
        if (item.requires && item.requires.length) append(scope, make("p", `Requires: ${item.requires.join(", ")}`, "tl-small"));
        if (item.source_url) append(meaning, make("p", undefined, "tl-small"), link(item.source_url));
        append(tr, vocab, native, meaning, scope); body.appendChild(tr);
      }
      append(wrap, table); append(section, wrap);
    }
    if (sources.length) { const sourceSection = make("section", undefined, "tl-detail-section"); append(sourceSection, make("h3", "Definition sources")); for (const url of sources) append(sourceSection, make("p", undefined, "tl-small"), link(url)); append(detail, sourceSection); }
    append(detail, section);
  }

  function normalizedText(value) { return String(value || "").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim(); }
  function searchScore(item, query, vocabulary) {
    const needle = normalizedText(query);
    if (!needle) return 1;
    const maps = mappingRows(item.id, vocabulary);
    const values = [item.id, item.label, item.description, ...(item.aliases || []),
      ...maps.flatMap((mapping) => [mapping.native, mapping.native_path, ...(mapping.aliases || [])])].map(normalizedText);
    if (values.some((value) => value === needle)) return 100;
    const orderedTokens = (value) => value.split(/\s+/).sort().join(" ");
    if (values.some((value) => orderedTokens(value) === orderedTokens(needle))) return 90;
    if (values.some((value) => value.startsWith(needle))) return 80;
    if (values.some((value) => value.includes(needle))) return 60;
    const tokens = values.join(" ").split(/\s+/);
    if (needle.split(/\s+/).every((word) => tokens.some((token) => token.startsWith(word)))) return 40;
    return 0;
  }

  function renderConceptList(query) {
    const category = $("category").value, vocabulary = $("vocabularyFilter").value;
    const normalized = String(query || "").trim().toLocaleLowerCase();
    const result = state.concepts.filter((item) => {
      if (item.kind === "group") return false;
      if (category && item.parentLabel !== category) return false;
      if (vocabulary && !mappingRows(item.id, vocabulary).length) return false;
      return !normalized || searchScore(item, normalized, vocabulary) > 0;
    }).sort((a, b) => normalized ? searchScore(b, normalized, vocabulary) - searchScore(a, normalized, vocabulary) || a.label.localeCompare(b.label) : a.label.localeCompare(b.label));
    if (!result.some((item) => item.id === state.selected)) state.selected = result[0] ? result[0].id : "";
    const list = $("conceptList"); clear(list);
    for (const concept of result) {
      const button = make("button", undefined, "tl-concept"); button.type = "button"; button.dataset.conceptId = concept.id; button.setAttribute("aria-current", state.selected === concept.id ? "true" : "false");
      append(button, make("strong", concept.label || concept.id), make("span", `${concept.id} · ${concept.parentLabel || "canonical"}`)); list.appendChild(button);
    }
    $("searchStatus").textContent = normalized ? `${result.length} matching concept${result.length === 1 ? "" : "s"}` : `${result.length} canonical concepts`; $("searchStatus").className = "tl-small";
    renderConceptDetail(state.conceptById.get(state.selected));
  }

  function normalizeMappings(catalog) {
    const rows = [];
    for (const solver of catalog.solvers || []) for (const term of solver.terms || []) rows.push(Object.assign({}, term, { source: solver.id, sourceName: solver.name || solver.id }));
    return rows;
  }

  function stat(number, label) { const node = make("div", undefined, "tl-stat"); append(node, make("strong", number), make("span", label)); return node; }
  function renderCoverage() {
    const coverage = state.catalog.coverage || {}, vocabulary = coverage.vocabulary || {}, adapters = coverage.simir_adapters || {};
    const summary = $("coverageSummary"); clear(summary); append(summary, stat(vocabulary.solver_count || 0, "solver vocabularies"), stat(state.catalog.canonical_concept_count || 0, "canonical concepts"), stat(adapters.adapter_count || 0, "registered SimIR adapters"));
    const cards = $("coverageCards"); clear(cards);
    for (const solver of state.catalog.solvers || []) { const card = make("article", undefined, "tl-coverage-card"); append(card, make("h3", solver.name || solver.id), make("p", solver.product || solver.id), make("p", `${solver.term_count || 0} mapped terms · mapping ${solver.mapping_version || "unspecified"}`)); if (solver.product_versions && solver.product_versions.length) append(card, make("p", `Documented versions: ${solver.product_versions.join(", ")}`)); if (solver.docs_url) append(card, link(solver.docs_url)); cards.appendChild(card); }
    const note = make("p", adapters.note || "Adapter registration is separate from solver installation, licensing, and scientific validation.", "tl-small"); cards.appendChild(note);
  }

  function formatLoss(loss) { return loss && loss.message ? loss.message : String(loss && loss.code || loss || "Unspecified mapping note"); }
  function renderResult(payload, operation) {
    state.result = payload; const output = $("translateOutput"); clear(output); const result = payload.result || payload;
    const needsReview = payload.success !== true || ["lossy", "conditional", "ambiguous", "unmapped"].includes(result.status) || result.unresolved_count > 0 ||
      (result.reports || []).some((report) => report.status !== "exact") ||
      Object.entries(result.counts || {}).some(([key, count]) => ["lossy", "conditional", "ambiguous", "unmapped"].includes(key) && count > 0);
    const status = $("translateStatus");
    status.textContent = payload.error ? `${operation} failed: ${payload.error}` : needsReview ? `${operation} needs review: inspect the mapping conditions and unresolved choices below.` : `${operation} completed with exact mappings.`;
    status.className = payload.error ? "tl-error" : needsReview ? "tl-warning" : "tl-status-success";
    if (payload.error && !payload.result) {
      append(output, make("h3", payload.error, "tl-result-output tl-error"));
      if (payload.error_code) append(output, make("p", payload.error_code, "tl-code"));
      append(output, make("p", "Correct the request or restore the runtime connection, then try again.", "tl-small"));
    } else if (operation === "Translation" && payload.kind === "term") {
      const heading = make("div", result.output || "No native output", "tl-result-output"); append(output, heading);
      const meta = make("p", `${result.status || "unmapped"} · canonical: ${result.canonical_id || "not resolved"}`, "tl-small"); append(output, meta);
      if (result.selected_mapping && Object.keys(result.selected_mapping).length) append(output, mappingSummary(result.selected_mapping));
      if (result.candidates && result.candidates.length) {
        append(output, make("h3", "Choose a meaning before translating", "tl-detail-section"));
        for (const candidate of result.candidates) {
          const candidateNode = make("button", undefined, "tl-candidate");
          candidateNode.type = "button"; candidateNode.dataset.canonicalId = candidate.id;
          append(candidateNode, make("strong", candidate.label || candidate.id), make("span", candidate.description || candidate.id));
          output.appendChild(candidateNode);
        }
      }
      if (result.alternatives && result.alternatives.length) append(output, make("p", `Other registered spellings: ${result.alternatives.join(", ")}`, "tl-small"));
    } else if (operation === "Translation" && payload.kind === "config") {
      append(output, make("h3", `${result.translated_key_count || 0} key${result.translated_key_count === 1 ? "" : "s"} translated`), make("p", `${result.unresolved_count || 0} unresolved path${result.unresolved_count === 1 ? "" : "s"}. Values are unchanged.`, "tl-small"));
      const pre = make("pre", globalThis.MetaClawYaml.serialize(result.config || {}, null, 2)); append(output, pre); renderReports(output, result.reports || []);
    } else if (operation === "Verification") {
      const ratio = Number(result.coverage_ratio || 0);
      append(output, make("h3", `${Number.isFinite(ratio) ? (ratio * 100).toFixed(1) : "0.0"}% mapped`, "tl-result-output"), make("p", `${result.mapped_count || 0} of ${result.total_source_representations || 0} representations map through the canonical registry.`, "tl-small"));
      const counts = make("div", undefined, "tl-pills"); for (const [key, value] of Object.entries(result.counts || {})) append(counts, pill(`${key}: ${value}`, ["unmapped", "ambiguous", "conditional"].includes(key) && value ? "warn" : "")); append(output, counts);
    }
    const losses = (result.losses || []).concat((result.reports || []).filter((item) => item.losses && item.losses.length).flatMap((item) => item.losses));
    if (losses.length) { const notes = make("div", undefined, "tl-result-notes"); append(notes, make("strong", "Registry notes")); for (const loss of losses.slice(0, 12)) append(notes, make("p", formatLoss(loss))); append(output, notes); }
    const raw = make("details", undefined, "tl-raw"); append(raw, make("summary", "Show machine-readable response"), make("pre", globalThis.MetaClawYaml.serialize(payload, null, 2))); append(output, raw);
    $("resultActions").hidden = false;
  }

  function mappingSummary(mapping) { const node = make("div", undefined, "tl-result-notes"); append(node, make("strong", `${mapping.native || "Native term"} · ${mapping.equivalence || "mapping"}`)); if (mapping.native_path) append(node, make("p", mapping.native_path, "tl-code")); if (mapping.notes) append(node, make("p", mapping.notes)); return node; }
  function renderReports(parent, reports) { if (!reports.length) return; const details = make("details", undefined, "tl-raw"); append(details, make("summary", "Review each configuration path")); const list = make("ul"); for (const report of reports.slice(0, 100)) { const item = make("li", undefined); append(item, make("strong", report.path || "path"), make("span", ` — ${report.status || "unmapped"}${report.output ? ` → ${report.output}` : ""}`)); list.appendChild(item); } append(details, list); parent.appendChild(details); }

  function parseJson(id, label) {
    try {
      const value = globalThis.MetaClawYaml.parse($(id).value || "{}");
      if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Use a YAML object, not an array or a scalar.");
      return value;
    } catch (error) {
      $(id).setAttribute("aria-invalid", "true");
      const details = $(id).closest("details"); if (details) details.open = true;
      $(id).focus();
      throw new Error(`${label} YAML is invalid: ${error.message}`);
    }
  }

  function setBusy(busy) {
    $("translateBtn").disabled = busy; $("verifyBtn").disabled = busy;
    $("translateOutput").setAttribute("aria-busy", String(busy));
  }

  function invalidateResult() {
    state.requestId += 1;
    if (state.pending) state.pending.abort();
    state.pending = null; state.result = null;
    setBusy(false); $("resultActions").hidden = true; clear($("translateOutput"));
    $("translateStatus").textContent = "Inputs changed. Translate or compare coverage to see an updated result.";
    $("translateStatus").className = "";
    for (const id of ["context", "config", "term"]) $(id).removeAttribute("aria-invalid");
  }

  async function runOperation(operation, prepare) {
    invalidateResult();
    const requestId = state.requestId;
    const controller = new AbortController(); state.pending = controller;
    try {
      // Validation is inside this catch boundary, including YAML parsing.
      const { url, options } = prepare();
      setBusy(true);
      $("translateStatus").textContent = operation === "Translation" ? "Translating through the canonical registry…" : "Comparing mapped representations…";
      const response = await requestJson(url, { ...options, signal: controller.signal });
      if (requestId !== state.requestId) return;
      const payload = response.payload;
      if (!response.httpOk) {
        payload.success = false;
        payload.error = payload.error || `HTTP ${response.status}`;
      }
      renderResult(payload, operation);
    } catch (error) {
      if (requestId !== state.requestId) return;
      $("translateStatus").textContent = error.message || "The runtime request failed. Try again.";
      $("translateStatus").className = "tl-error";
    } finally {
      if (requestId === state.requestId) { state.pending = null; setBusy(false); }
    }
  }

  async function translate(event) {
    if (event) event.preventDefault();
    await runOperation("Translation", () => {
      const mode = document.querySelector('input[name="mode"]:checked').value;
      const body = { source: $("source").value, target: $("target").value, strict: $("strict").checked,
        context: parseJson("context", "Context"), source_version: $("sourceVersion").value.trim(), target_version: $("targetVersion").value.trim() };
      if (mode === "term") {
        body.term = $("term").value.trim();
        if (!body.term) { $("term").setAttribute("aria-invalid", "true"); $("term").focus(); throw new Error("Enter a term or canonical concept to translate."); }
        body.representation = $("representation").value; body.model_assist = $("modelAssist").checked;
      } else body.config = parseJson("config", "Configuration");
      return { url: API.translate, options: { method: "POST", headers: { "Content-Type": "application/yaml" }, body: globalThis.MetaClawYaml.serialize(body), timeoutMs: body.model_assist ? 60000 : 15000 } };
    });
  }

  async function verify() {
    await runOperation("Verification", () => {
      const params = new URLSearchParams({ source: $("source").value, target: $("target").value });
      const sv = $("sourceVersion").value.trim(), tv = $("targetVersion").value.trim();
      if (sv) params.set("source_version", sv); if (tv) params.set("target_version", tv);
      return { url: `${API.verify}?${params}`, options: {} };
    });
  }

  async function loadCatalog() {
    setCatalogStatus("Loading the terminology registry…"); $("retryCatalog").hidden = true;
    try {
      const response = await requestJson(`${API.catalog}?include_terms=true`, { timeoutMs: 15000 });
      if (!response.httpOk || !response.payload.success) throw new Error(response.payload.error || `HTTP ${response.status}`);
      const catalog = response.payload.catalog;
      if (!catalog || !Array.isArray(catalog.hierarchy) || !Array.isArray(catalog.solvers)) throw new Error("The runtime returned an incomplete catalog.");
      state.catalog = catalog; state.concepts = flatten(catalog.hierarchy); state.conceptById = new Map(state.concepts.map((item) => [item.id, item])); state.mappings = normalizeMappings(catalog);
      buildVocabularyChoices(); populateFilters(); renderCoverage(); renderConceptList($("searchInput").value); setCatalogStatus(`${state.catalog.canonical_concept_count || state.concepts.length} canonical concepts · ${state.catalog.solver_count || 0} solver vocabularies loaded.`); $("retryCatalog").hidden = true;
      if (!state.result && !state.pending) {
        $("translateStatus").textContent = "Choose the source and target vocabulary to begin.";
        $("translateStatus").className = "";
      }
    } catch (error) {
      setCatalogStatus(`Terminology registry unavailable: ${error.message}`, "tl-error"); $("retryCatalog").hidden = false;
      $("searchStatus").textContent = "Retry the registry connection to browse concepts.";
      $("translationFields").disabled = true;
      $("translateStatus").textContent = "Translation is unavailable until the registry connection is restored.";
      clear($("coverageCards")); append($("coverageCards"), make("p", "Coverage is unavailable. Retry the registry connection.", "tl-small"));
    }
  }

  function switchPanel(panel) { for (const button of document.querySelectorAll(".tl-tabs [data-panel]")) button.setAttribute("aria-current", button.dataset.panel === panel ? "page" : "false"); $("browsePanel").hidden = panel !== "browse"; $("translatePanel").hidden = panel !== "translate"; $("coveragePanel").hidden = panel !== "coverage"; }
  document.querySelectorAll(".tl-tabs [data-panel]").forEach((button) => button.addEventListener("click", () => switchPanel(button.dataset.panel)));
  $("conceptList").addEventListener("click", (event) => { const button = event.target.closest("button[data-concept-id]"); if (!button) return; state.selected = button.dataset.conceptId; renderConceptList($("searchInput").value); });
  $("searchInput").addEventListener("input", () => renderConceptList($("searchInput").value));
  $("searchInput").addEventListener("keydown", (event) => { if (event.key === "Escape") { $("searchInput").value = ""; renderConceptList(""); } });
  $("clearSearch").addEventListener("click", () => { $("searchInput").value = ""; renderConceptList(""); $("searchInput").focus(); });
  document.querySelectorAll("[data-query]").forEach((button) => button.addEventListener("click", () => { $("searchInput").value = button.dataset.query; switchPanel("browse"); renderConceptList(button.dataset.query); }));
  ["category", "vocabularyFilter"].forEach((id) => $(id).addEventListener("change", () => renderConceptList($("searchInput").value)));
  document.querySelectorAll('input[name="mode"]').forEach((radio) => radio.addEventListener("change", () => { const isTerm = document.querySelector('input[name="mode"]:checked').value === "term"; $("termField").hidden = !isTerm; $("configField").hidden = isTerm; $("modelAssist").disabled = !isTerm; }));
  $("translateForm").addEventListener("input", invalidateResult);
  $("translateForm").addEventListener("change", invalidateResult);
  $("translateForm").addEventListener("submit", translate);
  $("verifyBtn").addEventListener("click", verify);
  $("translateOutput").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-canonical-id]");
    if (!button || !state.result) return;
    try {
      const context = parseJson("context", "Context");
      context.canonical_prefix = button.dataset.canonicalId;
      $("context").value = globalThis.MetaClawYaml.serialize(context, null, 2);
      translate();
    } catch (error) { $("translateStatus").textContent = error.message; $("translateStatus").className = "tl-error"; }
  });
  $("retryCatalog").addEventListener("click", loadCatalog);
  $("copyResult").addEventListener("click", async () => { if (!state.result) return; try { await navigator.clipboard.writeText(globalThis.MetaClawYaml.serialize(state.result, null, 2)); $("translateStatus").textContent = "Result copied."; } catch (_) { $("translateStatus").textContent = "Clipboard access is unavailable; use the machine-readable response."; } });
  $("downloadResult").addEventListener("click", () => { if (!state.result) return; const blob = new Blob([globalThis.MetaClawYaml.serialize(state.result, null, 2)], { type: "application/yaml" }), url = URL.createObjectURL(blob), anchor = make("a"); anchor.href = url; anchor.download = "metaclaw-terminology-report.yaml"; anchor.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); });
  loadCatalog();
})();
