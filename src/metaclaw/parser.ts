// Compatibility shim. The intent interpreter is now the single source of
// truth, but older imports in the codebase still point at parser.ts.
export * from "./intent-interpreter.js";
