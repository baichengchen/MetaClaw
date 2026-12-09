import type { YamlValue } from "./yaml-codec.mjs";
export const YAML_FRAME_MAX_BYTES: number;
export function encodeYamlFrame(value: YamlValue): Buffer;
export class YamlFrameReader {
  constructor(onDocument: (value: unknown) => void);
  push(chunk: Buffer): void;
  finish(): void;
}
