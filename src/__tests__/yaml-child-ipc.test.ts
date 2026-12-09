import { describe, expect, it } from "vitest";
import { encodeYamlFrame, YamlFrameReader } from "../utils/yaml-frame.js";
import { parsePythonPaperOutput } from "../utils/pdf-parser.js";
import { dumps } from "../utils/yaml-codec.mjs";

describe("owned YAML child IPC", () => {
  it("preserves Unicode/multiline events across arbitrary byte chunks and adjacent frames", () => {
    const values = [{ type: "message", sender: "λ", text: "one\ntwo" }, { type: "stop" }, null];
    for (const step of [1, 7, 64, 4096]) {
      const seen: unknown[] = [];
      const reader = new YamlFrameReader(value => seen.push(value));
      const bytes = Buffer.concat(values.map(encodeYamlFrame));
      for (let offset = 0; offset < bytes.length; offset += step) reader.push(bytes.subarray(offset, offset + step));
      reader.finish();
      expect(seen).toEqual(values);
    }
  });

  it("rejects old unframed, malformed, duplicate-key, invalid UTF-8 and truncated data", () => {
    const rawFrame = (body: Buffer) => Buffer.concat([Buffer.from(`METACLAW-YAML/1 ${body.length}\n`), body]);
    for (const bytes of [Buffer.from('{}\n'), Buffer.from('METACLAW-YAML/1 1048577\n'), Buffer.from('X'.repeat(64)), rawFrame(Buffer.from('a: 1\na: 2\n')), rawFrame(Buffer.from([255]))]) {
      const reader = new YamlFrameReader(() => { throw new Error('must not emit'); });
      expect(() => reader.push(bytes)).toThrow();
      expect(() => reader.push(encodeYamlFrame({ type: 'stop' }))).toThrow(/closed/);
    }
    const reader = new YamlFrameReader(() => {});
    reader.push(Buffer.from('METACLAW-YAML/1 4\na:'));
    expect(() => reader.finish()).toThrow(/Truncated/);
  });

  it("validates PDF structure after reading one complete YAML result", () => {
    const paper = { filePath: 'fixture.pdf', title: 'λ', abstract: '', rawText: 'a\nb', sections: [{ heading: 'A', level: 1, content: 'words' }], figures: [], tables: [], references: [] };
    expect(parsePythonPaperOutput(dumps(paper))).toEqual(paper);
    expect(() => parsePythonPaperOutput(dumps({ ...paper, references: [7] }))).toThrow(/references/);
    expect(() => parsePythonPaperOutput(dumps(paper) + 'title: duplicate\n')).toThrow();
  });
});
