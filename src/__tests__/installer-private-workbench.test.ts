import { afterEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { permittedWorkbenchAsset, readPrivateWorkbenchArchive, validatePrivateWorkbench } from "../installer/online/private-workbench.js";
import { parseInstallOptions } from "../installer/online/options.js";

const parent = path.resolve("tmp/private-workbench-installer-tests");
fs.mkdirSync(parent, { recursive: true });
const roots: string[] = [];
function fixture() {
  const root = fs.mkdtempSync(path.join(parent,"case-")); roots.push(root);
  fs.writeFileSync(path.join(root,"antenna.html"),"existing workbench");
  const manifest = {schema:"metaclaw.private-workbench/1",package_id:"test-private-01",
    files:[{path:"antenna.html",bytes:18}]};
  fs.writeFileSync(path.join(root,"manifest.json"),JSON.stringify(manifest));
  return { root, manifest };
}
afterEach(() => { for (const root of roots.splice(0)) {
  if (path.dirname(path.resolve(root)) !== parent) throw Error("Unsafe fixture cleanup");
  fs.rmSync(root,{recursive:true,force:true});
} });

describe("private installed workbench", () => {
  it("requires explicit paired sidecar archive and package identity", () => {
    expect(parseInstallOptions(["--private-workbench", "C:/private/workbench.zip", "--private-workbench-package-id", "test-private-01"]).privateWorkbenchPackageId).toBe("test-private-01");
    for (const args of [["--private-workbench", "C:/private/workbench.zip"], ["--private-workbench-package-id", "test-private-01"],
      ["--private-workbench", "C:/private/workbench.zip", "--private-workbench-package-id", "bad/id"]]) expect(()=>parseInstallOptions(args)).toThrow();
  });
  it("snapshots an absolute sidecar and rejects a linked ancestor", () => {
    const {root}=fixture(), archive=path.join(root,"workbench.zip");fs.writeFileSync(archive,"retained archive bytes");
    expect(readPrivateWorkbenchArchive(archive).toString()).toBe("retained archive bytes");
    expect(()=>readPrivateWorkbenchArchive("relative.zip")).toThrow("absolute");
    const link=path.join(root,"linked");fs.symlinkSync(root,link,"junction");
    expect(()=>readPrivateWorkbenchArchive(path.join(link,"workbench.zip"))).toThrow("Linked");
  });
  it("rejects a sidecar declaring a different package before promotion", () => {
    const {root}=fixture();expect(()=>validatePrivateWorkbench(root,"another-package")).toThrow("identity mismatch");
  });
  it("runs sidecar extraction through the existing bounded transaction", () => {
    const source=fs.readFileSync(new URL("../installer/online/install.ts",import.meta.url),"utf8");
    expect(source).toContain('unpack(transactionArchive, workbench, PRIVATE_WORKBENCH_MAX_BYTES + 256 * 1024, 2049)');
    expect(source).toContain('validatePrivateWorkbench(workbench, options.privateWorkbenchPackageId)');
    expect(source.indexOf('validatePrivateWorkbench(workbench')).toBeLessThan(source.indexOf('promoteInstallation(',source.indexOf('export async')));
    expect(source).toContain('Choose one private workbench archive source');
  });
  it("retains an explicit disabled-by-default package identity", () => {
    const {root} = fixture();
    expect(validatePrivateWorkbench(root)).toEqual({packageId:"test-private-01",files:1,bytes:18,
      relativeRoot:"application/private-workbench",enabledByDefault:false});
  });
  it.each(["../.env","_next/../.env","_next/.env","_next/a:stream.js","_next/a\\b.js","models/other.glb","manifest.json"])("rejects unowned resource %s", name => {
    expect(permittedWorkbenchAsset(name)).toBe(false);
  });
  it("rejects undeclared files before promotion", () => {
    const {root}=fixture();fs.writeFileSync(path.join(root,"extra.js"),"data");
    expect(()=>validatePrivateWorkbench(root)).toThrow("Unlisted");
  });
  it("rejects partial member content", () => {
    const {root}=fixture();fs.writeFileSync(path.join(root,"antenna.html"),"partial");
    expect(()=>validatePrivateWorkbench(root)).toThrow("Incomplete");
  });
  it("rejects a linked member", () => {
    const {root}=fixture();const outside=path.join(root,"outside");fs.mkdirSync(outside);
    fs.mkdirSync(path.join(root,"_next"));
    fs.symlinkSync(outside,path.join(root,"_next","linked"),"junction");
    expect(()=>validatePrivateWorkbench(root)).toThrow();
  });
});
