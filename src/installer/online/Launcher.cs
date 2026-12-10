using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;

[assembly: AssemblyTitle("MetaClaw Suite Launcher")]
[assembly: AssemblyProduct("MetaClaw")]
[assembly: AssemblyCompany("MetaHz")]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyFileVersion("1.0.0.0")]
[assembly: AssemblyInformationalVersion("1.0.0")]

internal static class Launcher {
  static void PlainPath(string path) {
    for (string p = Path.GetFullPath(path); !string.IsNullOrEmpty(p); p = Path.GetDirectoryName(p)) {
      if ((File.Exists(p) || Directory.Exists(p)) && (File.GetAttributes(p) & FileAttributes.ReparsePoint) != 0)
        throw new IOException("Linked suite paths are refused.");
    }
  }
  // Return -1 only for the unchanged legacy entry. An accepted suite failure
  // must never silently launch a second, different runtime.
  static int Suite(string root, string[] args) {
    // Older desktop shortcuts included the installation root explicitly.
    if (args.Length == 3 && args[0] == "--project" && args[2] == "--desktop-mode" &&
        string.Equals(Path.GetFullPath(args[1]).TrimEnd('\\'), root.TrimEnd('\\'), StringComparison.OrdinalIgnoreCase))
      args = new[] { "--desktop-mode" };
    bool explicitSuite = args.Length > 0 && args[0] == "--suite";
    if (!explicitSuite && args.Length != 0 && !(args.Length == 1 && args[0] == "--desktop-mode")) return -1;
    string slot = Path.Combine(root, "metaclaw-suite");
    string receipt = Path.Combine(slot, "SUITE_INSTALL.json");
    if (!File.Exists(receipt)) {
      if (explicitSuite) throw new IOException("An accepted MetaClaw suite is not installed.");
      return -1;
    }
    string script = Path.Combine(slot, "start_suite.ps1");
    PlainPath(receipt); PlainPath(script);
    if (!File.Exists(script) || new FileInfo(receipt).Length > 65536) throw new IOException("Suite launcher or receipt is invalid.");
    var parameters = new System.Collections.Generic.List<string>(new[] {
      "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", script, "-Slot", slot, "-LauncherEntry"
    });
    bool browser = true; bool portSeen = false; bool? tray = null;
    if (explicitSuite) for (int i = 1; i < args.Length; i++) {
      int port;
      if (args[i] == "--no-browser" && browser) browser = false;
      else if (args[i] == "--tray" && !tray.HasValue) tray = true;
      else if (args[i] == "--no-tray" && !tray.HasValue) tray = false;
      else if (args[i] == "--port" && !portSeen && ++i < args.Length && int.TryParse(args[i], out port) && port >= 1024 && port <= 65535 && port != 8505) {
        parameters.Add("-Port"); parameters.Add(port.ToString()); portSeen = true;
      } else throw new ArgumentException("Use --suite [--port 8517] [--no-browser] [--tray|--no-tray].");
    }
    if (browser) parameters.Add("-OpenWebsite");
    if (!(tray ?? browser)) parameters.Add("-NoTray");
    string powershell = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.System), @"WindowsPowerShell\v1.0\powershell.exe");
    var start = new ProcessStartInfo(powershell, string.Join(" ", parameters.Select(Quote))) {
      UseShellExecute = false, CreateNoWindow = true, WindowStyle = ProcessWindowStyle.Hidden, WorkingDirectory = root
    };
    using (var process = Process.Start(start)) {
      // The script owns 600 seconds including lock contention; allow final I/O.
      if (!process.WaitForExit(660000)) {
        process.Kill(); process.WaitForExit(5000);
        throw new IOException("Suite startup helper exceeded 11 minutes. The runtime was preserved; launch again to reconcile the same host. See session startup records under LocalAppData/MetaClaw/Suite.");
      }
      if (process.ExitCode == 10) {
        if (explicitSuite) throw new IOException("The installed suite is inactive; the previous runtime remains selected.");
        return -1;
      }
      if (process.ExitCode != 0)
        throw new IOException("MetaClaw suite activation failed (exit " + process.ExitCode + "). No legacy runtime was started. Check the suite receipt and retained session logs under LocalAppData/MetaClaw/Suite.");
      else if (tray ?? browser) {
        using (var desktop = Process.Start(new ProcessStartInfo(Assembly.GetExecutingAssembly().Location, "--suite-tray") {
          // Do not inherit the transient launcher's redirected log handles.
          UseShellExecute = true, WindowStyle = ProcessWindowStyle.Hidden, WorkingDirectory = root
        })) { }
      }
      return process.ExitCode;
    }
  }
  static string Quote(string s) {
    var b = new StringBuilder("\""); int slash = 0;
    foreach (char c in s) {
      if (c == '\\') { slash++; continue; }
      b.Append('\\', c == '"' ? slash * 2 + 1 : slash); slash = 0; b.Append(c);
    }
    b.Append('\\', slash * 2); return b.Append('"').ToString();
  }
  [STAThread]
  static int Main(string[] args) {
    try {
      string root = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location);
      if (args.Length == 1 && args[0] == "--suite-tray") return SuiteTray.Run(root);
      int suite = Suite(root, args);
      if (suite >= 0) return suite;
      string node = Path.Combine(root, "node", "node.exe");
      string app = Path.Combine(root, "application", "app.cjs");
      var start = new ProcessStartInfo(node, string.Join(" ", new[] { app }.Concat(args).Select(Quote))) { UseShellExecute = false, WorkingDirectory = root };
      start.EnvironmentVariables.Remove("NODE_OPTIONS");
      start.EnvironmentVariables["METACLAW_INSTALL_DIR"] = root;
      start.EnvironmentVariables["METACLAW_CONFIG_FILE"] = Path.Combine(root, ".env");
      using (var process = Process.Start(start)) { process.WaitForExit(); return process.ExitCode; }
    } catch (Exception ex) {
      string message = "MetaClaw launch failed: " + ex.Message;
      Console.Error.WriteLine(message);
      if (args.Length == 0 || args.Contains("--desktop-mode") || args.Contains("--suite-tray") ||
          (args.Contains("--suite") && !args.Contains("--no-browser") && !args.Contains("--no-tray")))
        System.Windows.Forms.MessageBox.Show(message, "MetaClaw", System.Windows.Forms.MessageBoxButtons.OK, System.Windows.Forms.MessageBoxIcon.Error);
      return 1;
    }
  }
}
