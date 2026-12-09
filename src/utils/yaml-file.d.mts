import type { YamlLimits, YamlWriteOptions } from './yaml-codec.mjs';
export function readYaml(file: string, limits?: YamlLimits): Promise<unknown>;
export function writeYaml(file: string, value: unknown, options?: YamlWriteOptions & { overwrite?: boolean }): Promise<string>;
