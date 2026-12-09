/**
 * PDF text extraction utility.
 *
 * Strategy:
 *  1. Call a co-located Python script (`python/utils/parse_pdf.py`) that uses
 *     PyMuPDF (fitz) or pdfminer.six to extract structured text.  The script
 *     writes bounded YAML to stdout.
 *  2. If Python is unavailable or the script fails, fall back to the `pdf-parse`
 *     npm package and run regex-based heuristics in TypeScript.
 */

import { execFile } from "node:child_process";
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loads } from "./yaml-codec.mjs";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type PaperSection = {
  heading: string;
  level: number; // 1=top, 2=sub, 3=subsub
  content: string;
};

export type FigureCaption = {
  label: string; // "Fig. 1", "Figure 2"
  caption: string;
};

export type TableData = {
  label: string;
  caption: string;
  rows: string[][];
};

export type ParsedPaper = {
  filePath: string;
  title: string;
  abstract: string;
  sections: PaperSection[];
  figures: FigureCaption[];
  tables: TableData[];
  references: string[];
  rawText: string;
};

// ---------------------------------------------------------------------------
// Python-based extraction
// ---------------------------------------------------------------------------

// Resolve script path — handles both ESM and standalone pkg .exe
let PYTHON_SCRIPT: string;
try {
  const dir = path.dirname(fileURLToPath(import.meta.url));
  PYTHON_SCRIPT = path.resolve(dir, "..", "..", "python", "utils", "parse_pdf.py");
} catch {
  // Standalone exe: assume python/ is next to the executable
  PYTHON_SCRIPT = path.resolve(path.dirname(process.execPath), "python", "utils", "parse_pdf.py");
}

function runPythonExtractor(pdfPath: string): Promise<ParsedPaper> {
  return new Promise((resolve, reject) => {
    // Try python3 first, then python
    const tryPython = (cmd: string, fallback?: string) => {
      execFile(
        cmd,
        [PYTHON_SCRIPT, pdfPath],
        { maxBuffer: 16 * 1024 * 1024, timeout: 120_000,
          env: { ...process.env, PYTHONPATH: [path.resolve(path.dirname(PYTHON_SCRIPT), ".."), process.env.PYTHONPATH].filter(Boolean).join(path.delimiter) } },
        (err, stdout, stderr) => {
          if (err && fallback) {
            tryPython(fallback);
            return;
          }
          if (err) {
            reject(new Error(`Python extraction failed: ${stderr || err.message}`));
            return;
          }
          try {
            const parsed = parsePythonPaperOutput(stdout);
            resolve(parsed);
          } catch (parseErr) {
            reject(new Error(`Failed to parse Python output: ${parseErr}`));
          }
        },
      );
    };
    tryPython("python3", "python");
  });
}

/** Validate owned extractor output before treating it as a structured paper. */
export function parsePythonPaperOutput(text: string): ParsedPaper {
  const value = loads(text, { maxBytes: 16 * 1024 * 1024, maxDepth: 24 });
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("PDF output must be a YAML mapping");
  const paper = value as Record<string, unknown>;
  for (const key of ["filePath", "title", "abstract", "rawText"]) {
    if (typeof paper[key] !== "string") throw new Error(`PDF output requires ${key} string`);
  }
  for (const key of ["sections", "figures", "tables", "references"]) {
    if (!Array.isArray(paper[key])) throw new Error(`PDF output requires ${key} sequence`);
  }
  if (!(paper.references as unknown[]).every(value => typeof value === "string")) throw new Error("Invalid PDF references");
  const mapping = (value: unknown): value is Record<string, unknown> => !!value && typeof value === "object" && !Array.isArray(value);
  if (!(paper.sections as unknown[]).every(section => mapping(section) && typeof section.heading === "string" && Number.isInteger(section.level) && typeof section.content === "string")) throw new Error("Invalid PDF sections");
  if (!(paper.figures as unknown[]).every(figure => mapping(figure) && typeof figure.label === "string" && typeof figure.caption === "string")) throw new Error("Invalid PDF figures");
  if (!(paper.tables as unknown[]).every(table => mapping(table) && typeof table.label === "string" && typeof table.caption === "string" && Array.isArray(table.rows) && table.rows.every(row => Array.isArray(row) && row.every(cell => typeof cell === "string")))) throw new Error("Invalid PDF tables");
  return paper as ParsedPaper;
}

// ---------------------------------------------------------------------------
// Fallback: pdf-parse npm package + TS regex heuristics
// ---------------------------------------------------------------------------

/** Try to dynamically import the optional `pdf-parse` package (v2 class API). */
async function extractTextViaPdfParse(pdfPath: string): Promise<string> {
  type PdfParseTextResult = {
    pages: Array<{ text: string }>;
  };
  type PdfParseInstance = {
    getText(): Promise<PdfParseTextResult>;
    destroy(): Promise<void>;
  };
  type PdfParseCtor = new (options: { data: Uint8Array }) => PdfParseInstance;
  type PdfParseModule = {
    PDFParse?: PdfParseCtor;
    default?: { PDFParse?: PdfParseCtor };
  };

  const pdfParseModule = (await import("pdf-parse")) as unknown as PdfParseModule;
  const PDFParse = pdfParseModule.PDFParse ?? pdfParseModule.default?.PDFParse;
  if (!PDFParse) {
    throw new Error("pdf-parse did not expose PDFParse.");
  }

  const buffer = await fs.readFile(pdfPath);
  const parser = new PDFParse({ data: new Uint8Array(buffer) });
  try {
    const textResult = await parser.getText();
    return textResult.pages.map((page) => page.text).join("\n");
  } finally {
    await parser.destroy().catch(() => {});
  }
}

// ---- Regex-based section detection (mirrors the Python version) ----

const HEADING_PATTERNS: RegExp[] = [
  // Roman numeral: "I. INTRODUCTION"
  /^([IVX]+)\.\s+(.+)$/gm,
  // Numbered: "1. Introduction" or "1) Introduction"
  /^(\d+)[.)]\s+([A-Z].+)$/gm,
  // ALL-CAPS heading on its own line
  /^([A-Z][A-Z ]{4,})$/gm,
  // Markdown style
  /^(#{1,3})\s+(.+)$/gm,
];

function detectSections(text: string): PaperSection[] {
  type HeadingHit = { pos: number; heading: string; level: number };
  const hits: HeadingHit[] = [];

  for (const pattern of HEADING_PATTERNS) {
    // Reset lastIndex for global patterns
    pattern.lastIndex = 0;
    let m: RegExpExecArray | null;
    while ((m = pattern.exec(text)) !== null) {
      const prefix = m[1] ?? "";
      const headingText = (m[2] ?? m[1] ?? "").trim();
      let level: number;
      if (prefix.startsWith("#")) {
        level = prefix.length;
      } else if (/^[IVX]+$/.test(prefix)) {
        level = 1;
      } else if (/^\d+$/.test(prefix)) {
        level = Number.parseInt(prefix, 10) < 20 ? 1 : 2;
      } else {
        level = 1;
      }
      hits.push({ pos: m.index, heading: headingText, level });
    }
  }

  if (hits.length === 0) return [];

  hits.sort((a, b) => a.pos - b.pos);

  // Deduplicate overlapping hits
  const deduped: HeadingHit[] = [];
  for (const h of hits) {
    if (deduped.length > 0 && Math.abs(h.pos - deduped[deduped.length - 1]!.pos) < 5) continue;
    deduped.push(h);
  }

  const sections: PaperSection[] = [];
  for (let i = 0; i < deduped.length; i++) {
    const hit = deduped[i]!;
    const end = i + 1 < deduped.length ? deduped[i + 1]!.pos : text.length;
    const lineEnd = text.indexOf("\n", hit.pos);
    const contentStart = lineEnd !== -1 ? lineEnd + 1 : hit.pos + hit.heading.length;
    const content = text.slice(contentStart, end).replace(/\s+/g, " ").trim();
    sections.push({ heading: hit.heading, level: hit.level, content });
  }
  return sections;
}

function detectTitle(text: string): string {
  const lines = text
    .split("\n")
    .map((l) => l.trim())
    .filter((l) => l.length > 0);
  const titleParts: string[] = [];
  for (const line of lines.slice(0, 10)) {
    if (/^(arXiv:|https?:\/\/|doi:|\d{4}[\s/])/i.test(line)) continue;
    if (line.length < 5) continue;
    if (/^abstract\b/i.test(line)) break;
    if (line.includes("@") || /^\d+\s+(Department|University|Institute)/i.test(line)) break;
    titleParts.push(line);
    if (titleParts.length >= 3) break;
  }
  return titleParts.join(" ") || "Untitled";
}

function detectAbstract(text: string): string {
  const match =
    /(?:^|\n)\s*Abstract[:\s\u2014-]*\n?(.*?)(?=\n\s*(?:[I1][.)]\s|1\s+Introduction|Introduction\b|\n[A-Z][A-Z ]{3,}\n))/is.exec(
      text,
    );
  if (match?.[1]) {
    const cleaned = match[1].replace(/\s+/g, " ").trim();
    if (cleaned.length > 30) return cleaned;
  }
  const idx = text.toLowerCase().indexOf("abstract");
  if (idx !== -1) {
    let chunk = text.slice(idx + "abstract".length, idx + 2500);
    const headingHit =
      /\n\s*(?:\d+[.)]\s+[A-Z]|[IVX]+[.)]\s+[A-Z]|[A-Z][A-Z ]{5,}\n)/.exec(chunk);
    if (headingHit) chunk = chunk.slice(0, headingHit.index);
    return chunk.replace(/\s+/g, " ").trim();
  }
  return "";
}

function detectFigures(text: string): FigureCaption[] {
  const results: FigureCaption[] = [];
  const pattern =
    /(Fig(?:ure|\.)\s*\d+[a-z]?)[.:\s\u2014-]*(.*?)(?=\n\s*\n|Fig(?:ure|\.)\s*\d|Table\s+\d|$)/gis;
  let m: RegExpExecArray | null;
  while ((m = pattern.exec(text)) !== null) {
    const label = (m[1] ?? "").trim();
    const caption = (m[2] ?? "").replace(/\s+/g, " ").trim();
    if (caption) results.push({ label, caption });
  }
  return results;
}

function detectTables(text: string): TableData[] {
  const results: TableData[] = [];
  const pattern =
    /(Table\s+\d+)[.:\s\u2014-]*(.*?)(?=\n\s*\n|Table\s+\d|Fig(?:ure|\.)\s*\d|$)/gis;
  let m: RegExpExecArray | null;
  while ((m = pattern.exec(text)) !== null) {
    const label = (m[1] ?? "").trim();
    const caption = (m[2] ?? "").replace(/\s+/g, " ").trim();
    results.push({ label, caption, rows: [] });
  }
  return results;
}

function detectReferences(text: string): string[] {
  const refs: string[] = [];
  const refMatch = /(?:References|REFERENCES|Bibliography)\s*\n/i.exec(text);
  if (!refMatch) return refs;
  const refText = text.slice(refMatch.index + refMatch[0].length);
  const entries = refText.match(/(?:\[\d+\]|\d+\.)\s+.+?(?=(?:\[\d+\]|\d+\.)\s|$)/gs);
  if (entries) {
    for (const entry of entries.slice(0, 100)) {
      const cleaned = entry.replace(/\s+/g, " ").trim();
      if (cleaned) refs.push(cleaned);
    }
  }
  return refs;
}

function buildParsedPaperFromText(filePath: string, rawText: string): ParsedPaper {
  return {
    filePath,
    title: detectTitle(rawText),
    abstract: detectAbstract(rawText),
    sections: detectSections(rawText),
    figures: detectFigures(rawText),
    tables: detectTables(rawText),
    references: detectReferences(rawText),
    rawText,
  };
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/**
 * Parse a PDF file and return structured paper content.
 *
 * Tries Python (PyMuPDF / pdfminer) first, then falls back to the `pdf-parse`
 * npm package with TypeScript heuristics.
 */
export async function parsePdf(pdfPath: string): Promise<ParsedPaper> {
  const resolved = path.resolve(pdfPath);

  // Strategy 1: Python script
  try {
    return await runPythonExtractor(resolved);
  } catch {
    // Python not available or script failed — try fallback
  }

  // Strategy 2: pdf-parse npm package + TS heuristics
  try {
    const rawText = await extractTextViaPdfParse(resolved);
    return buildParsedPaperFromText(resolved, rawText);
  } catch {
    // pdf-parse not available either
  }

  throw new Error(
    `Could not parse PDF "${resolved}". ` +
      "Install PyMuPDF (pip install PyMuPDF) or the pdf-parse npm package (npm i pdf-parse).",
  );
}
