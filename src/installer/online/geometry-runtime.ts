/** Provision the Windows CAD worker in its own installer-managed interpreter. */
import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { download, plainTree } from "./download.js";
import { stageWindowsCrt, type WindowsCrt } from "./windows-crt.js";

const PYTHON = "3.12.14";
const NUMPY = "2.5.4";
const USD_BREP = "1.0.1";
const UV_VERSION = "0.12.10";
const UV_WHEEL = {
  "url": "https://files.pythonhosted.org/packages/a6/88/e980985d93283c546374b6b9dfa486a28091c4c056226711e31bb0f722d1/uv-0.12.10-py3-none-win_amd64.whl",
  "sha256": "2ad71395c31b5db20c56327f62ee0299f75833308d4413284aba87324d092afa",
  "maxBytes": 20000000
};
const ROOT = "geometry-runtime";
const WORKER = "geometry/python";
export const GEOMETRY_WORKER_ENTRY = `${WORKER}/metaclaw_core/geometry/assistant_worker.py`;
export class GeometrySetupError extends Error {}

type Unpack = (archive: string, destination: string, maxBytes: number, maxFiles: number) => void;
export type ManagedGeometry = {
  verified: true;
  pythonVersion: string;
  relativeExecutable: string;
  numpyVersion: string;
  usdBrepVersion: string;
};

const CHECK = `
import json, struct, sys
from importlib.metadata import distribution, version
from pathlib import Path
assert sys.version.split()[0] == sys.argv[3] and struct.calcsize("P") == 8
assert Path(sys.executable).with_name("LICENSE.txt").is_file()
assert version("numpy") == sys.argv[4] and version("usd-brep") == sys.argv[5]
for name in ("numpy", "usd-brep"):
    package = distribution(name)
    assert any("licenses" in file.parts and package.locate_file(file).is_file() for file in package.files)
sys.path.insert(0, sys.argv[1])
from metaclaw_core.geometry.assistant_worker import GeometryWorkerService
service = GeometryWorkerService(Path(sys.argv[2]))
kernel = service.capabilities()["kernel"]
assert kernel["available"], kernel["reason"]
model = service.store.create("Installer CAD check")
route = "/api/geometry/models/" + model["id"] + "/assistant-call"
def call(tool, args):
    reply = service.dispatch("POST", route, json.dumps({"tool": tool, "arguments": args}).encode(), "application/json")
    assert reply["status"] == "ok", reply["summary"]
    return reply["result"]
call("add_box", {"part": "control", "role": "conductor", "material": "pec",
                 "min_mm": [0, 0, 0], "size_mm": [2, 3, 4]})
result = call("check_model", {})["kernel"]
assert result["ran"] and not result["refused"], result["refused"] or result.get("reason")
assert len(result["parts"]) == 1
assert abs(result["parts"][0]["volume_mm3"] - 24) < 1e-8
`;

export async function stageGeometryRuntime(
  stage: string, suiteSlot: string, cache: string, unpack: Unpack, windowsCrt?: WindowsCrt,
): Promise<ManagedGeometry> {
  plainTree(stage);
  const work = fs.mkdtempSync(path.join(stage, ".geometry-setup-"));
  const destination = path.join(stage, ROOT);
  const uvPython = path.join(work, "python");
  const env: NodeJS.ProcessEnv = Object.fromEntries(Object.entries(process.env)
    .filter(([key]) => !/^(UV_|PIP_|PYTHON|VIRTUAL_ENV$|CONDA|PXR_PLUGINPATH_NAME$|OMNISOLID_PLUGIN_PATH$|METACLAW_GEOMETRY_PYTHON$)/i.test(key)));
  Object.assign(env, {
    APPDATA: path.join(work, "appdata"),
    LOCALAPPDATA: path.join(work, "localappdata"),
    TEMP: path.join(work, "temp"),
    TMP: path.join(work, "temp"),
    UV_CACHE_DIR: path.join(cache, "geometry"),
    UV_PYTHON_INSTALL_DIR: uvPython,
    UV_NO_CONFIG: "1",
    UV_NO_PROGRESS: "1",
    CUDA_VISIBLE_DEVICES: "-1",
  });
  for (const directory of [env.APPDATA!, env.LOCALAPPDATA!, env.TEMP!]) fs.mkdirSync(directory);
  const run = (exe: string, args: string[]) => {
    const result = spawnSync(exe, args, {
      cwd: work, env, encoding: "utf8", timeout: 300_000, windowsHide: true, maxBuffer: 1024 * 1024,
    });
    if (result.error || result.status !== 0) {
      const reason = result.stderr?.trim().split(/\r?\n/).slice(-5).join("\n");
      throw new Error(result.error?.message ?? (reason || `exit ${result.status}`));
    }
  };
  try {
    plainTree(env.UV_CACHE_DIR!);
    console.log("Geometry Setup [1/3] Acquiring the dedicated Windows Python 3.12 interpreter...");
    const archive = await download(UV_WHEEL, path.join(cache, "geometry-bootstrap"));
    const tools = path.join(work, "uv");
    unpack(archive, tools, 50_000_000, 32);
    const uv = path.join(tools, `uv-${UV_VERSION}.data/scripts/uv.exe`);
    run(uv, ["python", "install", "--no-bin", "--no-registry", PYTHON]);
    const managed = path.join(uvPython, `cpython-${PYTHON}-windows-x86_64-none`);
    plainTree(managed);
    const python = path.join(managed, "python.exe");
    if (!fs.lstatSync(python).isFile()) throw new Error("The managed Geometry interpreter is absent");
    stageWindowsCrt(managed, windowsCrt);
    console.log("Geometry Setup [2/3] Acquiring USD BRep and NumPy...");
    run(uv, ["pip", "install", "--python", python, "--no-python-downloads", "--target",
      path.join(managed, "Lib/site-packages"), "--no-deps", "--only-binary", ":all:",
      "--index-url", "https://pypi.org/simple", `numpy==${NUMPY}`, `usd-brep==${USD_BREP}`]);
    fs.renameSync(managed, destination);

    console.log("Geometry Setup [3/3] Checking the native CAD build with the packaged worker...");
    const relativeExecutable = `${ROOT}/python.exe`;
    run(path.join(stage, relativeExecutable), ["-I", "-B", "-c", CHECK, path.join(suiteSlot, WORKER),
      path.join(work, "cad-check"), PYTHON, NUMPY, USD_BREP]);
    console.log("Geometry CAD build passed. Geometry will be available when Setup finishes.");
    return { verified: true, pythonVersion: PYTHON, relativeExecutable, numpyVersion: NUMPY,
      usdBrepVersion: USD_BREP };
  } catch (error) {
    throw new GeometrySetupError(`Geometry Setup failed. Rerun online MetaClaw Setup to retry. ${String(error)}`, { cause: error });
  } finally {
    const resolved = fs.realpathSync.native(work);
    if (path.dirname(resolved) === fs.realpathSync.native(stage)
        && path.basename(resolved).startsWith(".geometry-setup-")) {
      fs.rmSync(resolved, { recursive: true, force: true });
    }
  }
}
