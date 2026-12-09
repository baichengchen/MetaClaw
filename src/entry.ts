import { runCli } from "./cli/run-main.js";

process.title = "metaclaw";

runCli(process.argv).catch((err: unknown) => {
  console.error("MetaClaw fatal error:", err instanceof Error ? err.message : String(err));
  process.exit(1);
});
