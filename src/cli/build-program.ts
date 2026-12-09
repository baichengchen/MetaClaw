import { Command } from "commander";
import { registerMetaClawCommands } from "./command-registry.js";

export function buildProgram(): Command {
  const program = new Command()
    .name("metaclaw")
    .description(
      "MetaClaw local metasurface control CLI\n" +
        "Runs metasurface simulation, paper reproduction, review, fabrication export, overlay status, and messaging channels.\n\n" +
        "Quick start:\n" +
          "  metaclaw                       Start interactive REPL\n" +
          "  metaclaw --desktop-mode        Start persistent desktop app + web UI\n" +
          "  metaclaw simulate millimirror  Dispatch the configured skill\n" +
        "  metaclaw fabricate millimirror Export the fabrication model for a skill\n" +
        "  metaclaw paper-reproduce <p>   Run the MetaClaw paper workflow\n" +
        "  metaclaw list                  Show all skills\n" +
        "  metaclaw --overlay             Start with always-on-top overlay window\n\n" +
        "Overlay options:\n" +
        "  --overlay                      Enable always-on-top overlay window (requires Python 3.8+)\n" +
        "  --notify-interval <min>        Status notification interval in minutes (default: 5)\n" +
        "                                 Can also be set via METACLAW_NOTIFY_INTERVAL_MIN in .env\n\n" +
        "Workflow dispatch:\n" +
        "  Use simulate <skill> or paper-reproduce <path> for registered workflows.\n" +
        "  Legacy unbound design commands are disabled.",
    )
    .version("0.0.1", "-v, --version", "Show MetaClaw version")
    .helpOption("-h, --help", "Show help");

  registerMetaClawCommands(program);
  program.showHelpAfterError("(use --help or -h for usage)");

  return program;
}
