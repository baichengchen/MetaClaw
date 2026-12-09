import { readdirSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const WORKER_ROOT = fileURLToPath(new URL('../../', import.meta.url));

// Tests apply the schema to an empty database and seed through the new read-model triggers.
export const ACTIVATE_BROWSE_FIXTURE_SQL = 'UPDATE browse_control SET enabled = 1 WHERE id = 1';

/** SQLite statements, retaining the semicolon-delimited body of each CREATE TRIGGER. */
export function migrationStatements(text: string): string[] {
  const statements: string[] = [];
  const tokens = /--[^\n]*|\/\*[\s\S]*?\*\/|'(?:''|[^'])*'|"(?:""|[^"])*"|`(?:``|[^`])*`|\[[^\]]*\]|[A-Za-z_][\w]*|[;]|[^\s]|\s+/g;
  let statement = '';
  let previous = '';
  let trigger = false;
  let triggerEnd = false;
  for (const [token] of text.matchAll(tokens)) {
    if (token.startsWith('--') || token.startsWith('/*')) {
      statement += ' ';
      continue;
    }
    if (token === ';' && (!trigger || triggerEnd)) {
      if (statement.trim()) statements.push(statement.trim());
      statement = '';
      previous = '';
      trigger = false;
      triggerEnd = false;
      continue;
    }
    if (token.trim()) {
      const word = token.toUpperCase();
      if (word === 'TRIGGER' && /^\s*CREATE\s+(?:(?:TEMP|TEMPORARY)\s+)?$/i.test(statement)) trigger = true;
      triggerEnd = trigger && previous === ';' && word === 'END';
      previous = word;
    }
    statement += token;
  }
  if (statement.trim()) statements.push(statement.trim());
  return statements;
}

/** Every migration file in name order. */
export function migrationFiles(workerRoot = WORKER_ROOT): string[] {
  const directory = join(workerRoot, 'migrations');
  return readdirSync(directory)
    .filter((f) => f.endsWith('.sql'))
    .sort()
    .map((f) => join(directory, f));
}

