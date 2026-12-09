import type { YamlValue, YamlLimits, YamlWriteOptions } from './yaml-codec.mjs';
export function serialize(value: unknown, options?: YamlWriteOptions | null, indentation?: number): string;
export function parse(value: string | Uint8Array | null, options?: YamlLimits): YamlValue;
export function equal(a: unknown, b: unknown): boolean;
export const codec: Readonly<Pick<typeof import('./yaml-codec.mjs'), 'loads' | 'dumps' | 'loadAll' | 'dumpAll' | 'YamlError'> & { serialize: typeof serialize; parse: typeof parse; equal: typeof equal }>;
