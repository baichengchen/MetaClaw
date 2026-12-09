// A single SQLite statement rebuilds and optionally activates the read models.
import { writeFileSync } from 'node:fs';

export function browseRebuildStatements(activate = false): string[] {
  return [`UPDATE browse_control SET enabled = 1 WHERE id = 1 AND enabled = ${activate ? 0 : 1}`];
}

if (import.meta.main) {
  const [option, file, ...rest] = process.argv.slice(2);
  const activate = rest.length === 1 && rest[0] === '--activate';
  if (option !== '--out' || !file || (rest.length > 0 && !activate)) {
    console.error('Usage: node tools/rebuild-browse.ts --out <new-sql-file> [--activate]');
    process.exitCode = 2;
  } else {
    writeFileSync(file, browseRebuildStatements(activate).join(';\n') + ';\n', { flag: 'wx' });
    process.stdout.write(`Saved the D1 browse rebuild to ${file}.\n`);
  }
}
