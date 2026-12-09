import { describe, it, expect, beforeEach, afterEach } from "vitest";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import {
  loadCustomSkills,
  addCustomSkill,
  removeCustomSkill,
  renderSkillCommandTemplate,
  saveCustomSkills,
} from "../metaclaw/skill-registry.js";

async function makeTempDir(): Promise<string> {
  return await fs.mkdtemp(path.join(os.tmpdir(), "metaclaw-skills-"));
}

describe("skill registry", () => {
  let tmpDir: string;

  beforeEach(async () => {
    tmpDir = await makeTempDir();
  });

  afterEach(async () => {
    await fs.rm(tmpDir, { recursive: true, force: true });
  });

  it("returns empty array when no skills file exists", async () => {
    const skills = await loadCustomSkills(tmpDir);
    expect(skills).toEqual([]);
  });

  it("adds a skill and persists it", async () => {
    const skills = await addCustomSkill(tmpDir, {
      name: "post-process",
      description: "Run post-processing script",
      commandTemplate: "python Code/post.py {projectPath}",
    });
    expect(skills).toHaveLength(1);
    expect(skills[0].name).toBe("post-process");
    expect(skills[0].commandTemplate).toBe("python Code/post.py {projectPath}");

    // Should persist across load
    const reloaded = await loadCustomSkills(tmpDir);
    expect(reloaded).toHaveLength(1);
    expect(reloaded[0].name).toBe("post-process");
  });

  it("normalizes skill names to lowercase", async () => {
    await addCustomSkill(tmpDir, {
      name: "MySkill",
      description: "Test",
      commandTemplate: "echo hello",
    });
    const skills = await loadCustomSkills(tmpDir);
    expect(skills[0].name).toBe("myskill");
  });

  it("replaces a skill if the same name is added again", async () => {
    await addCustomSkill(tmpDir, {
      name: "myskill",
      description: "v1",
      commandTemplate: "echo v1",
    });
    await addCustomSkill(tmpDir, {
      name: "myskill",
      description: "v2",
      commandTemplate: "echo v2",
    });
    const skills = await loadCustomSkills(tmpDir);
    expect(skills).toHaveLength(1);
    expect(skills[0].commandTemplate).toBe("echo v2");
  });

  it("removes a skill by name", async () => {
    await addCustomSkill(tmpDir, {
      name: "alpha",
      description: "A",
      commandTemplate: "echo alpha",
    });
    await addCustomSkill(tmpDir, {
      name: "beta",
      description: "B",
      commandTemplate: "echo beta",
    });
    const after = await removeCustomSkill(tmpDir, "alpha");
    expect(after.map((s) => s.name)).toEqual(["beta"]);

    const reloaded = await loadCustomSkills(tmpDir);
    expect(reloaded.map((s) => s.name)).toEqual(["beta"]);
  });

  it("silently no-ops when removing a skill that does not exist", async () => {
    await addCustomSkill(tmpDir, {
      name: "keep",
      description: "K",
      commandTemplate: "echo keep",
    });
    const after = await removeCustomSkill(tmpDir, "nonexistent");
    expect(after.map((s) => s.name)).toEqual(["keep"]);
  });

  it("rejects invalid skill names", async () => {
    await expect(
      addCustomSkill(tmpDir, {
        name: "has spaces",
        description: "Bad",
        commandTemplate: "echo bad",
      }),
    ).rejects.toThrow();

    await expect(
      addCustomSkill(tmpDir, {
        name: "",
        description: "Empty",
        commandTemplate: "echo empty",
      }),
    ).rejects.toThrow();
  });

  it("rejects empty command template", async () => {
    await expect(
      addCustomSkill(tmpDir, {
        name: "noop",
        description: "No command",
        commandTemplate: "   ",
      }),
    ).rejects.toThrow("command template cannot be empty");
  });
});

describe("renderSkillCommandTemplate", () => {
  it("substitutes all placeholders", () => {
    const result = renderSkillCommandTemplate(
      "python {projectPath}/script.py --input {instruction} --prompt {prompt}",
      {
        instruction: "run millimirror",
        prompt: "run millimirror",
        projectPath: "D:/MetaClaw",
      },
    );
    expect(result).toBe(
      "python D:/MetaClaw/script.py --input run millimirror --prompt run millimirror",
    );
  });

  it("leaves unknown placeholders intact", () => {
    const result = renderSkillCommandTemplate("echo {instruction} {unknown}", {
      instruction: "hello",
      prompt: "hello",
      projectPath: "/root",
    });
    expect(result).toBe("echo hello {unknown}");
  });

  it("{project} and {projectPath} are both substituted", () => {
    const result = renderSkillCommandTemplate("cd {project} && cd {projectPath}", {
      instruction: "x",
      prompt: "x",
      projectPath: "/root",
    });
    expect(result).toBe("cd /root && cd /root");
  });
});
