export type TomlScalar = boolean | number | string;
export type TomlValue = TomlScalar | TomlValue[] | TomlTable;
export interface TomlTable { [key: string]: TomlValue }
export interface TomlLimits { maxBytes?: number; maxDepth?: number; maxNodes?: number }
export class TomlError extends Error { constructor(message: string) }
export const DEFAULT_LIMITS: Readonly<{ maxBytes: number; maxDepth: number; maxNodes: number }>;
export function loads(input: string | Uint8Array, options?: TomlLimits): TomlTable;
export function dumps(value: { [key: string]: unknown }, options?: TomlLimits): string;
