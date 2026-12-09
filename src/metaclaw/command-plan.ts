import type { MetaClawAction } from "./parser.js";
import type { MetaClawSkillDef } from "./skill-loader.js";
import type {
  MetaClawConsolePlanTask,
  MetaClawConsoleRoutingDecision,
} from "./llm-provider.js";

export type NormalizedConsolePlanTask = {
  id: string;
  action: MetaClawConsolePlanTask["action"];
  skill?: string;
  solver?: MetaClawConsolePlanTask["solver"];
  params: Record<string, string>;
  paper_path?: string;
  run_simulation?: boolean;
  description?: string;
  llm_response?: string;
  depends_on: string[];
  parallel_group?: string;
  reason?: string;
};

export type ConsolePlanValidation = {
  ok: boolean;
  tasks: NormalizedConsolePlanTask[];
  errors: string[];
};

export type ConsoleExecutionBatch = {
  mode: "serial" | "parallel";
  tasks: NormalizedConsolePlanTask[];
};

const MAX_CONSOLE_PLAN_TASKS = 12;
const MAX_CONSOLE_TASK_PARAMS = 24;
const SAFE_TASK_ID_PATTERN = /^[a-z][a-z0-9_-]{0,63}$/;
const SAFE_PARAM_KEY_PATTERN = /^[a-z][a-z0-9_]{0,63}$/;
const UNSAFE_OBJECT_KEYS = new Set(["__proto__", "constructor", "prototype"]);

function normalizeTaskId(task: MetaClawConsolePlanTask, index: number): string {
  return task.id?.trim() || `task_${index + 1}`;
}

function normalizeTask(task: MetaClawConsolePlanTask, index: number): NormalizedConsolePlanTask {
  return {
    id: normalizeTaskId(task, index),
    action: task.action,
    skill: task.skill?.trim() || undefined,
    solver: task.solver,
    params: { ...(task.params ?? {}) },
    paper_path: task.paper_path?.trim() || undefined,
    run_simulation: task.run_simulation,
    description: task.description?.trim() || undefined,
    llm_response: task.llm_response?.trim() || undefined,
    depends_on: Array.isArray(task.depends_on) ? task.depends_on.filter(Boolean) : [],
    parallel_group: task.parallel_group?.trim() || undefined,
    reason: task.reason?.trim() || undefined,
  };
}

function requiresSkill(action: NormalizedConsolePlanTask["action"]): boolean {
  return (
    action === "model" ||
    action === "simulate" ||
    action === "fabricate" ||
    action === "canonical_model_construct"
  );
}

const CANONICAL_CONTROL_PLANE_ACTIONS = new Set<NormalizedConsolePlanTask["action"]>([
  "canonical_model_construct",
  "canonical_model_validate",
  "solver_capabilities_negotiate",
  "solver_project_generate",
  "solver_preflight",
  "solver_solve",
  "solver_results_inspect",
]);

function requiresPaperPath(action: NormalizedConsolePlanTask["action"]): boolean {
  return action === "paper_reproduce";
}

export function validateConsolePlan(
  decision: MetaClawConsoleRoutingDecision,
  skills: MetaClawSkillDef[],
): ConsolePlanValidation {
  const tasks = decision.tasks.map((task, index) => normalizeTask(task, index));
  const errors: string[] = [];
  const seenIds = new Set<string>();
  const skillMap = new Map(skills.map((skill) => [skill.key.toLowerCase(), skill]));

  if (tasks.length > MAX_CONSOLE_PLAN_TASKS) {
    errors.push(`Plan exceeds ${MAX_CONSOLE_PLAN_TASKS} tasks.`);
  }

  for (const task of tasks) {
    if (seenIds.has(task.id)) {
      errors.push(`Duplicate task id: ${task.id}`);
    }
    seenIds.add(task.id);

    if (CANONICAL_CONTROL_PLANE_ACTIONS.has(task.action)) {
      errors.push(
        `Task ${task.id} (${task.action}) requires the canonical workflow dispatcher; the legacy console executor cannot dispatch it.`,
      );
    }

    if (!SAFE_TASK_ID_PATTERN.test(task.id)) {
      errors.push(`Task id "${task.id}" must match ${SAFE_TASK_ID_PATTERN}.`);
    }

    const paramEntries = Object.entries(task.params);
    if (paramEntries.length > MAX_CONSOLE_TASK_PARAMS) {
      errors.push(`Task ${task.id} exceeds ${MAX_CONSOLE_TASK_PARAMS} parameters.`);
    }
    for (const [key, value] of paramEntries) {
      if (UNSAFE_OBJECT_KEYS.has(key) || !SAFE_PARAM_KEY_PATTERN.test(key)) {
        errors.push(`Task ${task.id} has unsafe parameter key "${key}".`);
      }
      if (value.length > 1_000 || /\p{Cc}/u.test(value)) {
        errors.push(`Task ${task.id} parameter "${key}" is not a bounded plain-text value.`);
      }
    }

    if (requiresSkill(task.action)) {
      if (!task.skill) {
        errors.push(`Task ${task.id} (${task.action}) is missing a skill.`);
      } else {
        const skill = skillMap.get(task.skill.toLowerCase());
        if (!skill) {
          errors.push(`Task ${task.id} references unknown skill "${task.skill}".`);
        } else if (skill.implemented === false) {
          errors.push(`Task ${task.id} references unavailable skill "${task.skill}".`);
        }
      }
    }

    if (requiresPaperPath(task.action) && !task.paper_path) {
      errors.push(`Task ${task.id} requires paper_path.`);
    }
  }

  for (const task of tasks) {
    const uniqueDependencies = new Set(task.depends_on);
    if (uniqueDependencies.size !== task.depends_on.length) {
      errors.push(`Task ${task.id} contains duplicate dependencies.`);
    }
    for (const dep of task.depends_on) {
      if (dep === task.id) {
        errors.push(`Task ${task.id} cannot depend on itself.`);
      } else if (!seenIds.has(dep)) {
        errors.push(`Task ${task.id} depends on unknown task "${dep}".`);
      }
    }
  }

  const dependencyMap = new Map(tasks.map((task) => [task.id, task.depends_on]));
  const visiting = new Set<string>();
  const visited = new Set<string>();
  const hasCycle = (id: string): boolean => {
    if (visiting.has(id)) return true;
    if (visited.has(id)) return false;
    visiting.add(id);
    for (const dependency of dependencyMap.get(id) ?? []) {
      if (dependencyMap.has(dependency) && hasCycle(dependency)) return true;
    }
    visiting.delete(id);
    visited.add(id);
    return false;
  };
  if ([...dependencyMap.keys()].some((id) => hasCycle(id))) {
    errors.push("Plan contains a dependency cycle.");
  }

  return {
    ok: errors.length === 0,
    tasks,
    errors,
  };
}

export function buildActionFromConsoleTask(
  task: NormalizedConsolePlanTask,
): MetaClawAction | null {
  switch (task.action) {
    case "help":
      return { type: "help" };
    case "status":
      return { type: "status" };
    case "list_skills":
      return { type: "list_skills" };
    case "learn_project":
      return { type: "learn_project" };
    case "start_flask":
      return { type: "flask_start" };
    case "stop_flask":
      return { type: "flask_stop" };
    case "start_hfss":
      return { type: "hfss_start" };
    case "close_hfss":
      return { type: "hfss_close" };
    case "model":
      return task.skill ? { type: "hfss_model", skillKey: task.skill, params: task.params } : null;
    case "simulate":
      return task.skill ? { type: "simulate", skillKey: task.skill, params: task.params } : null;
    case "fabricate":
      return task.skill ? { type: "fabricate", skillKey: task.skill, params: task.params } : null;
    case "run_simulation":
      return { type: "hfss_run_simulation" };
    case "generate_reports":
      return { type: "hfss_generate_reports" };
    case "paper_reproduce":
      return task.paper_path
        ? {
            type: "paper_reproduce",
            paperPath: task.paper_path,
            runSimulation: task.run_simulation === true,
          }
        : null;
    case "multiphysics_generate":
      return {
        type: "multiphysics_generate",
        description:
          task.description ||
          task.params.description ||
          task.reason ||
          "Generate electromechanical CAD and PyAEDT payload.",
        llmResponse: task.llm_response || task.params.llm_response,
      };
    case "canonical_model_construct":
    case "canonical_model_validate":
    case "solver_capabilities_negotiate":
    case "solver_project_generate":
    case "solver_preflight":
    case "solver_solve":
    case "solver_results_inspect":
      return null;
    case "pause":
      return { type: "pause" };
    case "resume_engine":
      return { type: "resume_engine" };
    case "exit":
      return { type: "exit" };
    default:
      return null;
  }
}

export function canRunConsoleTaskInParallel(
  task: NormalizedConsolePlanTask,
  skills: MetaClawSkillDef[],
): boolean {
  if (task.action === "help" || task.action === "status" || task.action === "list_skills") {
    return true;
  }

  if (task.action === "simulate" && task.skill) {
    const skill = skills.find((entry) => entry.key.toLowerCase() === task.skill?.toLowerCase());
    return skill?.engine === "tmm";
  }

  return false;
}

export function buildConsoleExecutionBatches(
  tasks: NormalizedConsolePlanTask[],
  skills: MetaClawSkillDef[],
): ConsoleExecutionBatch[] {
  const batches: ConsoleExecutionBatch[] = [];
  const completed = new Set<string>();
  const pending = [...tasks];

  while (pending.length > 0) {
    const ready = pending.filter((task) => task.depends_on.every((dep) => completed.has(dep)));
    if (ready.length === 0) {
      throw new Error("Plan contains unresolved dependencies or a cycle.");
    }

    const first = ready[0];
    if (canRunConsoleTaskInParallel(first, skills)) {
      const groupTasks: NormalizedConsolePlanTask[] = [];
      const constrainedGroup = first.parallel_group;
      for (const task of ready) {
        if (!canRunConsoleTaskInParallel(task, skills)) {
          break;
        }
        if (constrainedGroup && task.parallel_group !== constrainedGroup) {
          break;
        }
        if (!constrainedGroup && task.parallel_group) {
          break;
        }
        groupTasks.push(task);
      }
      if (groupTasks.length > 1) {
      batches.push({ mode: "parallel", tasks: groupTasks });
      for (const task of groupTasks) {
        completed.add(task.id);
        const index = pending.findIndex((entry) => entry.id === task.id);
        if (index >= 0) {
          pending.splice(index, 1);
        }
      }
        continue;
      }
    }

    batches.push({ mode: "serial", tasks: [first] });
    completed.add(first.id);
    pending.splice(
      pending.findIndex((task) => task.id === first.id),
      1,
    );
  }

  return batches;
}
