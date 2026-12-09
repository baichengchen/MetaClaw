import path from "node:path";

const root = path.resolve(__dirname, "..");
process.env.METACLAW_INSTALL_DIR = root;
process.env.METACLAW_CONFIG_FILE = path.join(root, ".env");
process.chdir(root);
void import("../../cli/run-main.js").then(({ runCli }) => runCli(process.argv)).catch((error: unknown) => {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
});
