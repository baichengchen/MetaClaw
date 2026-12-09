#!/usr/bin/env node
/** Explicit legacy import/readable YAML export; never mutates the input. */
import { readYaml, writeYaml } from '../src/utils/yaml-file.mjs';
import { dumps } from '../src/utils/yaml-codec.mjs';

const args = process.argv.slice(2);
if (!['validate', 'import'].includes(args[0]) || !args[1]
    || args[0] === 'validate' && args.length !== 2
    || args[0] === 'import' && (args.length < 3 || args.length > 4 || args[3] && args[3] !== '--overwrite')) {
  console.error('Usage: node scripts/yaml-data.mjs validate <input> | import <input> <output.yaml> [--overwrite]');
  process.exitCode = 2;
} else {
  try {
    const value = await readYaml(args[1]);
    if (args[0] === 'import') await writeYaml(args[2], value, { overwrite: args[3] === '--overwrite' });
    console.log(dumps({ status: 'valid', action: args[0], ...(args[2] ? { output: args[2] } : {}) }));
  } catch (error) { console.error(error.message); process.exitCode = 1; }
}
