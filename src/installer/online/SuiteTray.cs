using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;

// One desktop owner per user Suite state root. Runtime control always returns to
// start_suite's exact PID/start-time/path/listener/installed-identity verifier.
internal sealed class SuiteTray : ApplicationContext {
  const uint Callback = 0x8000 + 77;
  const uint Add = 0, Modify = 1, Delete = 2;
  const uint NifMessage = 0x01, NifIcon = 0x02, NifTip = 0x04, NifGuid = 0x20, NifShowTip = 0x80;
  [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
  struct NotifyData {
    public uint size; public IntPtr window; public uint id, flags, message; public IntPtr icon;
    [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)] public string tip;
    public uint state, stateMask;
    [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 256)] public string info;
    public uint timeout;
    [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 64)] public string title;
    public uint infoFlags; public Guid guid; public IntPtr balloonIcon;
  }
  [StructLayout(LayoutKind.Sequential)] struct IconId { public uint size; public IntPtr window; public uint id; public Guid guid; }
  [StructLayout(LayoutKind.Sequential)] struct Rect { public int left, top, right, bottom; }
  [DllImport("shell32.dll", CharSet = CharSet.Unicode)] static extern bool Shell_NotifyIcon(uint operation, ref NotifyData data);
  [DllImport("shell32.dll")] static extern int Shell_NotifyIconGetRect(ref IconId id, out Rect rect);
  [DllImport("user32.dll")] static extern bool DestroyIcon(IntPtr icon);
  [DllImport("user32.dll")] static extern bool SetForegroundWindow(IntPtr window);
  [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern uint RegisterWindowMessage(string message);
  sealed class TrayWindow : Form {
    public Action<Message> MessageReceived;
    protected override void WndProc(ref Message message) { if (MessageReceived != null) MessageReceived(message); base.WndProc(ref message); }
  }
  readonly string root, dataRoot, stateFile;
  readonly Guid iconGuid;
  readonly FileStream lease;
  readonly JavaScriptSerializer json = new JavaScriptSerializer { MaxJsonLength = 1048576 };
  readonly TrayWindow window = new TrayWindow();
  readonly ContextMenuStrip menu = new ContextMenuStrip();
  readonly ToolStripMenuItem status = new ToolStripMenuItem("Starting runtime…");
  readonly ToolStripMenuItem restart = new ToolStripMenuItem("Restart runtime");
  readonly ToolStripMenuItem quit = new ToolStripMenuItem("Quit MetaClaw");
  readonly System.Windows.Forms.Timer timer = new System.Windows.Forms.Timer { Interval = 3000 };
  readonly uint taskbarCreated = RegisterWindowMessage("TaskbarCreated");
  NotifyData icon;
  Icon art;
  bool busy, registered, disposed, observedRunning;
  string url = "http://127.0.0.1:8517", state = "starting", detail = "Starting runtime";

  public static int Run(string root) {
    string data = Path.Combine(Environment.GetEnvironmentVariable("LOCALAPPDATA") ?? Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), @"MetaClaw\Suite");
    AssertPlain(root); AssertPlain(data);
    Directory.CreateDirectory(data);
    string lockPath = Path.Combine(data, "tray.lock"); AssertPlain(lockPath);
    var lease = AcquireTrayLease(lockPath);
    if (lease == null) return 0;
    using (lease) {
      byte[] owner = Encoding.UTF8.GetBytes(new JavaScriptSerializer().Serialize(new {
        pid = Process.GetCurrentProcess().Id, started_at_utc = Process.GetCurrentProcess().StartTime.ToUniversalTime().ToString("o")
      }));
      lease.SetLength(0); lease.Write(owner, 0, owner.Length); lease.Flush(true);
      Application.EnableVisualStyles();
      Application.SetCompatibleTextRenderingDefault(false);
      using (var context = new SuiteTray(root, data, lease)) Application.Run(context);
    }
    return 0;
  }
  static FileStream AcquireTrayLease(string path) {
    var deadline = Stopwatch.StartNew();
    while (true) {
      try { return new FileStream(path, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.Read); }
      catch (IOException error) {
        int code = Marshal.GetHRForException(error) & 0xffff;
        if (code != 32 && code != 33) throw;
      }
      // Another launcher can hold the lease before publishing its receipt, or
      // release it while quitting. Retry the lease before reporting a conflict.
      if (VerifyTrayOwner(path)) return null;
      if (deadline.ElapsedMilliseconds >= 5000)
        throw new IOException("Another tray owner could not be verified; it was preserved.");
      Thread.Sleep(100);
    }
  }
  static bool VerifyTrayOwner(string path) {
    try {
      using (var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
      using (var reader = new StreamReader(file)) {
        if (file.Length > 65536) return false;
        var owner = new JavaScriptSerializer().Deserialize<Dictionary<string, object>>(reader.ReadToEnd());
        object pid, started;
        DateTime start;
        if (owner == null || !owner.TryGetValue("pid", out pid) || !(pid is int) ||
            !owner.TryGetValue("started_at_utc", out started) || !DateTime.TryParse(started as string, out start)) return false;
        using (var process = Process.GetProcessById((int)pid))
          return process.StartTime.ToUniversalTime().Ticks == start.ToUniversalTime().Ticks &&
                 string.Equals(process.MainModule.FileName, System.Reflection.Assembly.GetExecutingAssembly().Location, StringComparison.OrdinalIgnoreCase);
      }
    } catch (IOException) { return false; }
      catch (ArgumentException) { return false; }
      catch (InvalidOperationException) { return false; }
      catch (System.ComponentModel.Win32Exception) { return false; }
  }
  static void AssertPlain(string path) {
    for (string item = Path.GetFullPath(path); !string.IsNullOrEmpty(item); item = Path.GetDirectoryName(item))
      if ((File.Exists(item) || Directory.Exists(item)) && (File.GetAttributes(item) & FileAttributes.ReparsePoint) != 0)
        throw new IOException("Linked tray installation/data paths are refused.");
  }
  static Guid DeterministicIconGuid(string root) {
    // Stable per install path so Windows preserves taskbar visibility across upgrades
    // without colliding with isolated temporary test fixtures.
    string canonical = "metaclaw.suite-tray/1:" + Path.GetFullPath(root).TrimEnd('\\').ToLowerInvariant();
    using (var sha = SHA256.Create()) {
      byte[] hash = sha.ComputeHash(Encoding.UTF8.GetBytes(canonical));
      byte[] bytes = new byte[16];
      Array.Copy(hash, bytes, 16);
      bytes[6] = (byte)((bytes[6] & 0x0f) | 0x50);
      bytes[8] = (byte)((bytes[8] & 0x3f) | 0x80);
      return new Guid(bytes);
    }
  }
  SuiteTray(string root, string data, FileStream lease) {
    this.root = root; dataRoot = data; this.lease = lease; stateFile = Path.Combine(data, "tray-state.json");
    iconGuid = DeterministicIconGuid(root);
    menu.Items.Add(status); status.Enabled = false;
    menu.Items.Add(new ToolStripSeparator());
    menu.Items.Add("Open MetaHz", null, (s, e) => Open("https://metahz.ai/?runtime=" + Uri.EscapeDataString(url)));
    menu.Items.Add("Open local dashboard", null, (s, e) => Open(url + "/dashboard"));
    menu.Items.Add("Refresh status", null, (s, e) => Begin("status"));
    menu.Items.Add(new ToolStripSeparator());
    menu.Items.Add(restart); menu.Items.Add(quit);
    restart.Click += (s, e) => Begin("restart");
    quit.Click += (s, e) => Begin("quit");
    window.MessageReceived = HandleMessage;
    art = RuntimeIcon();
    icon = new NotifyData { size = (uint)Marshal.SizeOf(typeof(NotifyData)), window = window.Handle, id = 1, flags = NifMessage | NifIcon | NifTip | NifGuid | NifShowTip, message = Callback, icon = art.Handle, tip = "MetaClaw — starting runtime", info = "", title = "", guid = iconGuid };
    for (int attempt = 0; attempt < 3 && !registered; attempt++) {
      registered = Shell_NotifyIcon(Add, ref icon);
      if (!registered && attempt < 2) Thread.Sleep(400);
    }
    if (!registered) throw new IOException("Windows refused the MetaClaw notification icon.");
    timer.Tick += (s, e) => Begin("status"); timer.Start();
    SaveState(); Begin("status");
  }
  static Icon MakeIcon(Color color) {
    using (var image = new Bitmap(32, 32)) {
      using (var graphics = Graphics.FromImage(image)) {
        graphics.Clear(Color.Transparent); graphics.SmoothingMode = System.Drawing.Drawing2D.SmoothingMode.AntiAlias;
        using (var brush = new SolidBrush(color)) graphics.FillEllipse(brush, 1, 1, 30, 30);
        using (var font = new Font("Segoe UI", 18, FontStyle.Bold, GraphicsUnit.Pixel))
          graphics.DrawString("M", font, Brushes.White, 5, 4);
      }
      IntPtr handle = image.GetHicon();
      try { return (Icon)Icon.FromHandle(handle).Clone(); } finally { DestroyIcon(handle); }
    }
  }
  Icon RuntimeIcon() {
    string path = Path.Combine(root, "metaclaw.ico");
    if (File.Exists(path)) { AssertPlain(path); using (var installed = new Icon(path, 32, 32)) return (Icon)installed.Clone(); }
    return MakeIcon(Color.FromArgb(226, 113, 34));
  }
  void HandleMessage(Message message) {
    if ((uint)message.Msg == taskbarCreated) { registered = Shell_NotifyIcon(Add, ref icon); SaveState(); }
    if ((uint)message.Msg != Callback) return;
    int action = message.LParam.ToInt32();
    if (action == 0x203) Open(url + "/dashboard");
    else if (action == 0x202 || action == 0x205 || action == 0x7b) { SetForegroundWindow(window.Handle); menu.Show(Cursor.Position); }
  }
  void Open(string target) {
    try { Process.Start(new ProcessStartInfo(target) { UseShellExecute = true }); }
    catch (Exception e) { Report("error", "Could not open browser: " + e.Message); }
  }
  static bool IsTransientStartupError(Exception failure) {
    string message = failure.Message ?? "";
    return message.IndexOf("still being reconciled", StringComparison.OrdinalIgnoreCase) >= 0 ||
           message.IndexOf("launch ownership is unresolved", StringComparison.OrdinalIgnoreCase) >= 0 ||
           message.IndexOf("without a verified listener", StringComparison.OrdinalIgnoreCase) >= 0;
  }
  void Begin(string action) {
    if (busy || disposed) return;
    busy = true; restart.Enabled = false; quit.Enabled = false;
    Task.Factory.StartNew(() => {
      Dictionary<string, object> result = null; Exception failure = null;
      try {
        if (action == "quit" || action == "restart") result = Control("stop");
        if (action == "restart") { Start(); result = Control("status"); }
        if (action == "status") result = Control("status");
      } catch (Exception e) { failure = e; }
      if (!window.IsDisposed) window.BeginInvoke((Action)(() => {
        busy = false; restart.Enabled = true; quit.Enabled = true;
        if (failure != null) {
          if (action == "status" && !observedRunning && IsTransientStartupError(failure)) {
            timer.Interval = 3000;
            Report("starting", "Starting runtime…");
            return;
          }
          Report("error", failure.Message);
          if (action != "status") MessageBox.Show(failure.Message + "\nNo runtime was force-terminated. Check its status before retrying.", "MetaClaw", MessageBoxButtons.OK, MessageBoxIcon.Warning);
          return;
        }
        if (result.ContainsKey("url")) url = Convert.ToString(result["url"]);
        bool running = result.ContainsKey("running") && Convert.ToBoolean(result["running"]);
        bool allowed = result.ContainsKey("shutdown_allowed") && Convert.ToBoolean(result["shutdown_allowed"]);
        if (running) { observedRunning = true; timer.Interval = 15000; }
        Report(running ? "running" : "stopped", running ? (allowed ? "Runtime running" : "Runtime running — active work") : "Runtime stopped");
        // Ordinary Stop ends the host. Keep the desktop owner available so an
        // immediate relaunch can reuse it even while the next status is pending.
        if (action == "quit") ExitThread();
      }));
    });
  }
  Dictionary<string, object> Control(string command) {
    string output = Script("-Control " + command, command == "stop" ? 130000 : 45000);
    var result = json.Deserialize<Dictionary<string, object>>(output);
    if (result == null || !result.ContainsKey("schema") || Convert.ToString(result["schema"]) != "metaclaw.suite-control/1")
      throw new IOException("Installed runtime control returned an invalid receipt.");
    return result;
  }
  void Start() { Script("", 660000, false); }
  string Script(string extra, int timeout, bool capture = true) {
    string slot = Path.Combine(root, "metaclaw-suite"), script = Path.Combine(slot, "start_suite.ps1");
    if (!File.Exists(script)) throw new IOException("Installed suite launcher is missing.");
    string powershell = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.System), @"WindowsPowerShell\v1.0\powershell.exe");
    var settings = new ProcessStartInfo(powershell, "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File " + Quote(script) + " -Slot " + Quote(slot) + " -LauncherEntry " + extra) {
      UseShellExecute = false, CreateNoWindow = true, WindowStyle = ProcessWindowStyle.Hidden, WorkingDirectory = root,
      // A newly detached host may inherit pipe handles on Windows even when its
      // own outputs have been redirected. Startup needs only the helper status;
      // waiting for pipe EOF would wait until that fresh host exits.
      RedirectStandardOutput = capture, RedirectStandardError = capture
    };
    using (var process = Process.Start(settings)) {
      var output = capture ? process.StandardOutput.ReadToEndAsync() : null;
      var error = capture ? process.StandardError.ReadToEndAsync() : null;
      if (!process.WaitForExit(timeout)) {
        // This is our transient control helper only. Never terminate the host.
        process.Kill(); process.WaitForExit(5000);
        throw new IOException("Runtime control timed out; completion is unknown. No runtime was force-terminated.");
      }
      if (process.ExitCode != 0) throw new IOException("Runtime control refused. " + (capture ? SafeDetail(error.Result) : "Check the retained suite session logs."));
      if (!capture) return "";
      if (output.Result.Length > 1048576) throw new IOException("Runtime control response exceeded its bound.");
      return output.Result;
    }
  }
  static string SafeDetail(string value) {
    // PowerShell errors contain the fixed local control reason, never tokens.
    string trimmed = value.Trim(); return trimmed.Length > 900 ? trimmed.Substring(0, 900) : trimmed;
  }
  static string Quote(string value) { return "\"" + value.Replace("\"", "\\\"") + "\""; }
  void Report(string next, string message) {
    state = next; detail = message; status.Text = message.Length > 90 ? message.Substring(0, 90) + "…" : message;
    icon.tip = "MetaClaw — " + (next == "error" ? "needs attention" : message);
    if (icon.tip.Length > 127) icon.tip = icon.tip.Substring(0, 127);
    var nextArt = next == "error" ? MakeIcon(Color.Firebrick) : next == "stopped" ? MakeIcon(Color.Gray) : RuntimeIcon();
    icon.icon = nextArt.Handle; Shell_NotifyIcon(Modify, ref icon); art.Dispose(); art = nextArt; SaveState();
  }
  void SaveState() {
    var id = new IconId { size = (uint)Marshal.SizeOf(typeof(IconId)), window = window.Handle, id = 1, guid = iconGuid };
    Rect rectangle; int located = registered ? Shell_NotifyIconGetRect(ref id, out rectangle) : -1;
    var receipt = new { schema = "metaclaw.suite-tray/1", observed_at_utc = DateTime.UtcNow.ToString("o"), pid = Process.GetCurrentProcess().Id,
      installation_root = root, state = state, detail = detail, url = url, notification_icon_registered = registered,
      notification_icon_located = located == 0, running = !disposed, controls = new[] { "Open MetaHz", "Open local dashboard", "Refresh status", "Restart runtime", "Quit MetaClaw" } };
    string temp = stateFile + ".new";
    try {
      AssertPlain(stateFile); AssertPlain(temp);
      using (var file = new FileStream(temp, FileMode.Create, FileAccess.Write, FileShare.None)) {
        byte[] bytes = Encoding.UTF8.GetBytes(json.Serialize(receipt)); file.Write(bytes, 0, bytes.Length); file.Flush(true);
      }
      if (File.Exists(stateFile)) File.Replace(temp, stateFile, null); else File.Move(temp, stateFile);
    } catch (IOException) { /* Tray status evidence must not kill a working desktop owner. */ }
      catch (UnauthorizedAccessException) { /* Keep the desktop controls available if evidence storage becomes read-only. */ }
  }
  protected override void Dispose(bool disposing) {
    if (!disposed) {
      disposed = true; timer.Stop(); if (registered) Shell_NotifyIcon(Delete, ref icon); registered = false;
      state = "closed"; detail = "Tray closed"; SaveState(); timer.Dispose(); menu.Dispose(); art.Dispose(); window.Dispose();
    }
    base.Dispose(disposing);
  }
}
