/**
 * MetaClaw custom skill registry.
 * Borrowed and adapted from openclaw-core/src/metaclaw/skill-registry.ts.
 *
 * Skills are stored in .metaclaw/custom-skills.yaml at the MetaClaw project root.
 * Historical files may contain arbitrary shell templates. They remain
 * readable for migration/removal, but MetaClaw no longer executes or creates
 * them; production extensions use typed tool schemas and bounded runners.
 *
 * Example:
 *   metaclaw> skill add post-process => python python/simulation/post_process.py {projectPath}
 *   metaclaw> run skill post-process
 */

import fs from "node:fs/promises";
import path from "node:path";
import { loads, dumps, type YamlValue } from "../utils/yaml-codec.mjs";

const METACLAW_DIR = ".metaclaw";
const SKILLS_FILE = "custom-skills.yaml";
const LEGACY_SKILLS_FILE = "custom-skills.json";
const MAX_SKILLS_FILE_BYTES = 1024 * 1024;
const MAX_CUSTOM_SKILLS = 128;
const MAX_COMMAND_TEMPLATE_CHARS = 16_384;

export type MetaClawCustomSkill = {
  name: string;
  description: string;
  commandTemplate: string;
  workingDirectory?: string;
};

type StoredSkillsFile = {
  version: 1;
  skills: MetaClawCustomSkill[];
};

function normalizeSkillName(name: string): string {
  return name.trim().toLowerCase();
}

function validateSkill(skill: MetaClawCustomSkill): MetaClawCustomSkill {
  const name = normalizeSkillName(skill.name);
  if (!name) throw new Error("Skill name cannot be empty.");
  if (!/^[a-z0-9_-]+$/.test(name)) {
    throw new Error(`Skill name "${name}" must only contain letters, numbers, - or _.`);
  }
  const commandTemplate = skill.commandTemplate.trim();
  if (!commandTemplate) throw new Error("Skill command template cannot be empty.");
  if (
    commandTemplate.length > MAX_COMMAND_TEMPLATE_CHARS ||
    /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/.test(commandTemplate)
  ) {
    throw new Error("Skill command template is oversized or contains control characters.");
  }
  if (skill.description.length > 1_024) throw new Error("Skill description is too long.");
  if (
    skill.workingDirectory &&
    (skill.workingDirectory.length > 1_024 || /[\u0000-\u001f\u007f]/.test(skill.workingDirectory))
  ) {
    throw new Error("Skill working directory is invalid.");
  }
  return {
    name,
    description: skill.description.trim() || `Custom MetaClaw skill: ${name}`,
    commandTemplate,
    workingDirectory: skill.workingDirectory?.trim() || undefined,
  };
}

function resolveSkillFile(projectPath: string): string {
  return path.join(projectPath, METACLAW_DIR, SKILLS_FILE);
}

export async function loadCustomSkills(
  projectPath: string,
): Promise<MetaClawCustomSkill[]> {
  let skillPath = resolveSkillFile(projectPath);
  try {
    await fs.access(skillPath);
  } catch (error) {
    if (error && typeof error === 'object' && 'code' in error && error.code === 'ENOENT') {
      // Read-only compatibility with user-created historical records. All
      // subsequent writes use the canonical YAML path and preserve this input.
      skillPath = path.join(projectPath, METACLAW_DIR, LEGACY_SKILLS_FILE);
    }
  }
  try {
    const stat = await fs.lstat(skillPath);
    if (!stat.isFile() || stat.isSymbolicLink() || stat.size > MAX_SKILLS_FILE_BYTES) return [];
    const raw = await fs.readFile(skillPath, "utf8");
    const parsed = loads(raw, { maxBytes: MAX_SKILLS_FILE_BYTES }) as Partial<StoredSkillsFile>;
    if (parsed.version !== 1 || !Array.isArray(parsed.skills) || parsed.skills.length > MAX_CUSTOM_SKILLS) {
      return [];
    }

    const valid: MetaClawCustomSkill[] = [];
    const names = new Set<string>();
    for (const skill of parsed.skills) {
      if (!skill || typeof skill !== "object") continue;
      if (typeof skill.name !== "string" || typeof skill.commandTemplate !== "string") continue;
      try {
        const normalized = validateSkill({
            name: skill.name,
            description:
              typeof skill.description === "string" ? skill.description : "",
            commandTemplate: skill.commandTemplate,
            workingDirectory:
              typeof skill.workingDirectory === "string"
                ? skill.workingDirectory
                : undefined,
          });
        if (names.has(normalized.name)) return [];
        names.add(normalized.name);
        valid.push(normalized);
      } catch {
        // skip invalid entries
      }
    }
    return valid;
  } catch {
    return [];
  }
}

export async function saveCustomSkills(
  projectPath: string,
  skills: MetaClawCustomSkill[],
): Promise<void> {
  if (skills.length > MAX_CUSTOM_SKILLS) throw new Error("Too many custom skills.");
  const normalized = skills.map((s) => validateSkill(s));
  if (new Set(normalized.map((skill) => skill.name)).size !== normalized.length) {
    throw new Error("Custom skill names must be unique.");
  }
  const dir = path.join(projectPath, METACLAW_DIR);
  await fs.mkdir(dir, { recursive: true });
  const payload: StoredSkillsFile = { version: 1, skills: normalized };
  const destination = resolveSkillFile(projectPath);
  try {
    const existing = await fs.lstat(destination);
    if (!existing.isFile() || existing.isSymbolicLink()) {
      throw new Error("Custom skill registry destination is not a regular file.");
    }
  } catch (error) {
    if (!(error && typeof error === "object" && "code" in error && error.code === "ENOENT")) throw error;
  }
  const data = { ...payload, skills: payload.skills.map(({ workingDirectory, ...skill }) => (
    workingDirectory ? { ...skill, workingDirectory } : skill
  )) };
  const text = dumps(data as unknown as YamlValue, { maxBytes: MAX_SKILLS_FILE_BYTES });
  if (Buffer.byteLength(text, "utf8") > MAX_SKILLS_FILE_BYTES) {
    throw new Error("Custom skill registry exceeds its byte limit.");
  }
  const temporary = path.join(
    dir,
    `.${SKILLS_FILE}.${process.pid}.${Date.now().toString(36)}.${Math.random().toString(36).slice(2)}.tmp`,
  );
  let handle: fs.FileHandle | null = null;
  try {
    handle = await fs.open(temporary, "wx", 0o600);
    await handle.writeFile(text, "utf8");
    await handle.sync();
    await handle.close();
    handle = null;
    await fs.rename(temporary, destination);
  } catch (error) {
    await handle?.close().catch(() => {});
    await fs.unlink(temporary).catch(() => {});
    throw error;
  }
}

export async function addCustomSkill(
  projectPath: string,
  skill: MetaClawCustomSkill,
): Promise<MetaClawCustomSkill[]> {
  const current = await loadCustomSkills(projectPath);
  const normalized = validateSkill(skill);
  // Replace if name already exists
  const filtered = current.filter((s) => s.name !== normalized.name);
  filtered.push(normalized);
  await saveCustomSkills(projectPath, filtered);
  return filtered;
}

export async function removeCustomSkill(
  projectPath: string,
  name: string,
): Promise<MetaClawCustomSkill[]> {
  const current = await loadCustomSkills(projectPath);
  const normalized = normalizeSkillName(name);
  const filtered = current.filter((s) => s.name !== normalized);
  await saveCustomSkills(projectPath, filtered);
  return filtered;
}

/**
 * Render a legacy template for migration/display only. The returned string is
 * never passed to a shell by MetaClaw.
 * Available placeholders: {instruction}, {prompt}, {project}, {projectPath}
 */
export function renderSkillCommandTemplate(
  template: string,
  values: { instruction: string; prompt: string; projectPath: string },
): string {
  const subs: Record<string, string> = {
    instruction: values.instruction,
    prompt: values.prompt,
    project: values.projectPath,
    projectPath: values.projectPath,
  };
  let rendered = template;
  for (const [key, value] of Object.entries(subs)) {
    rendered = rendered.replaceAll(`{${key}}`, value);
  }
  return rendered;
}
