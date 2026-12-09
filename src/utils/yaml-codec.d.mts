export type YamlScalar = null | boolean | number | bigint | string;
export type YamlValue = YamlScalar | YamlValue[] | { [key: string]: YamlValue };
export interface YamlLimits { maxBytes?: number; maxDepth?: number; maxNodes?: number }
export interface YamlWriteOptions extends YamlLimits { sortKeys?: boolean; indent?: number }
export class YamlError extends Error { constructor(message: string) }
export const DEFAULT_LIMITS: Readonly<{ maxBytes: number; maxDepth: number; maxNodes: number }>;
export function loads(input: string | Uint8Array, options?: YamlLimits): YamlValue;
export function dumps(value: YamlValue, options?: YamlWriteOptions): string;
export function loadAll(input: string | Uint8Array, options?: YamlLimits): YamlValue[];
export function dumpAll(values: YamlValue[], options?: YamlWriteOptions): string;
