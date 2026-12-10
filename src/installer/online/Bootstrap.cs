using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;

[assembly: AssemblyTitle("MetaClaw Online Installer")]
[assembly: AssemblyProduct("MetaClaw")]
[assembly: AssemblyCompany("MetaHz")]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyFileVersion("1.0.0.0")]
[assembly: AssemblyInformationalVersion("1.0.0")]

// The executable contains compressed application code, never Node or Python.
internal static class Bootstrap {
  private const string NodeUrl = "@NODE_URL@";
  private const string NodeHash = "@NODE_SHA256@";
  private const string PayloadHash = "@PAYLOAD_SHA256@";
  internal static string Quote(string value) {
    var b = new StringBuilder("\""); int slash = 0;
    foreach (char c in value) {
      if (c == '\\') { slash++; continue; }
      b.Append('\\', c == '"' ? 2 * slash + 1 : slash); slash = 0; b.Append(c);
    }
    b.Append('\\', slash * 2); return b.Append('"').ToString();
  }
  static string Hash(string file) {
    using (var stream = File.OpenRead(file)) using (var sha = SHA256.Create())
      return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
  }
  static void PlainDirectory(string target) {
    for (var p = new DirectoryInfo(Path.GetFullPath(target)); p != null; p = p.Parent)
      if (p.Exists && (p.Attributes & FileAttributes.ReparsePoint) != 0) throw new IOException("Linked setup directory");
  }
  static string Value(string[] args, string name) {
    int index = Array.IndexOf(args, name);
    if (index < 0) return null;
    if (Array.LastIndexOf(args, name) != index || index + 1 == args.Length || args[index + 1].StartsWith("--"))
      throw new Exception("Missing or duplicate " + name + " value");
    return args[index + 1];
  }
  static bool ContainsPath(string parent, string child) {
    string left = Path.GetFullPath(parent).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
    string right = Path.GetFullPath(child).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
    return right.Equals(left, StringComparison.OrdinalIgnoreCase)
      || right.StartsWith(left + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase);
  }
  static int Main(string[] args) {
    if (args.Contains("--help")) {
      Console.WriteLine("MetaClaw online installer\nDownloads Node.js, Python 3.11.7 and pinned binary dependencies. If the suite includes Geometry Studio, online Setup also installs its separate Python 3.12 CAD runtime.\nOptions: --dir <folder> --cache <folder> --torch <build> --offline --reuse-dependencies-from <installed-folder> --silent --no-register --no-desktop-shortcut\nOffline requires cached pinned Node.js and a qualified existing Python environment. Explicit reuse copies dependencies only, not settings or user data.\nNo PDF, Node.js, Python, PyTorch, OpenCV or HFSS environment is embedded.");
      return 0;
    }
    string stage = null;
    try {
      if (!Environment.Is64BitOperatingSystem) throw new Exception("Windows x64 is required.");
      Console.WriteLine("MetaClaw online installer - preparing verified application files...");
      string parent = Path.Combine(Path.GetTempPath(), "MetaClawOnlineSetup");
      bool offline = args.Contains("--offline");
      string cache = Path.GetFullPath(Value(args, "--cache") ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "MetaClawDownloads"));
      string reuse = Value(args, "--reuse-dependencies-from");
      if (reuse != null) {
        if (!Path.IsPathRooted(reuse) || (reuse.Length >= 2 && reuse[1] == ':' && (reuse.Length < 3 || (reuse[2] != '\\' && reuse[2] != '/'))))
          throw new Exception("Dependency reuse requires an absolute installation directory");
        reuse = Path.GetFullPath(reuse); PlainDirectory(reuse);
        if (!Directory.Exists(reuse)) throw new IOException("Dependency source installation is missing");
        string destination = Path.GetFullPath(Value(args, "--dir") ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "MetaClaw"));
        foreach (string target in new[] { destination, cache, parent })
          if (ContainsPath(reuse, target) || ContainsPath(target, reuse))
            throw new IOException("Dependency source overlaps installation destination, download cache or temporary setup");
      }
      PlainDirectory(parent); Directory.CreateDirectory(parent);
      stage = Path.Combine(parent, Guid.NewGuid().ToString("N")); Directory.CreateDirectory(stage);
      string payload = Path.Combine(stage, "application.zip");
      using (var src = Assembly.GetExecutingAssembly().GetManifestResourceStream("application.zip"))
      using (var dst = new FileStream(payload, FileMode.CreateNew)) src.CopyTo(dst);
      if (Hash(payload) != PayloadHash) throw new IOException("Application payload hash mismatch.");
      using (var zip = ZipFile.OpenRead(payload)) {
        long total = 0;
        var names = new System.Collections.Generic.HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var entry in zip.Entries) {
          total += entry.Length;
          if (total > 150000000 || !names.Add(entry.FullName) || entry.FullName.Contains("/") || entry.FullName.Contains("\\") || entry.FullName.Contains(":") || entry.FullName.StartsWith(".")) throw new IOException("Unsafe application archive.");
          entry.ExtractToFile(Path.Combine(stage, entry.FullName), false);
        }
      }
      PlainDirectory(cache);
      string cached = Path.Combine(cache, NodeHash);
      if (File.Exists(cached)) {
        if ((File.GetAttributes(cached) & FileAttributes.ReparsePoint) != 0 || Hash(cached) != NodeHash) throw new IOException("Cached Node.js hash mismatch.");
      } else {
        if (offline) throw new IOException("Offline installation requires pinned Node.js in the existing download cache; network fallback is disabled.");
        Directory.CreateDirectory(cache);
        Console.WriteLine("Downloading Node.js from nodejs.org...");
        string partial = Path.Combine(cache, ".node-" + Guid.NewGuid().ToString("N"));
        ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
        try {
          var request = (HttpWebRequest)WebRequest.Create(NodeUrl);
          request.AllowAutoRedirect = false; request.Timeout = 120000; request.ReadWriteTimeout = 120000;
          using (var response = (HttpWebResponse)request.GetResponse()) {
            if (response.StatusCode != HttpStatusCode.OK || response.ContentLength > 100000000) throw new IOException("Node.js download rejected.");
            using (var source = response.GetResponseStream()) using (var dest = new FileStream(partial, FileMode.CreateNew)) {
              byte[] buffer = new byte[1048576]; long total = 0; int count;
              while ((count = source.Read(buffer, 0, buffer.Length)) != 0) {
                total += count; if (total > 100000000) throw new IOException("Node.js exceeds download limit.");
                dest.Write(buffer, 0, count);
              }
            }
          }
          if (Hash(partial) != NodeHash) throw new IOException("Node.js download hash mismatch.");
          File.Move(partial, cached);
        } finally { if (File.Exists(partial)) File.Delete(partial); }
      }
      string node = Path.Combine(stage, "node.exe"); File.Copy(cached, node, false);
      var command = new[] { Path.Combine(stage, "install.cjs") }.Concat(args);
      var start = new ProcessStartInfo(node, string.Join(" ", command.Select(Quote))) { UseShellExecute = false, WorkingDirectory = stage };
      start.EnvironmentVariables.Remove("NODE_OPTIONS");
      while (true) {
        int exitCode;
        using (var child = Process.Start(start)) { child.WaitForExit(); exitCode = child.ExitCode; }
        if (exitCode != 3 || args.Contains("--silent") || Console.IsInputRedirected) return exitCode;
        Console.Error.WriteLine("Geometry Setup could not finish. Enter R to retry or press Enter to close.");
        if (!String.Equals(Console.ReadLine(), "R", StringComparison.OrdinalIgnoreCase)) return exitCode;
      }
    } catch (Exception ex) {
      Console.Error.WriteLine("Setup failed: " + ex.Message);
      if (stage != null) Console.Error.WriteLine("Setup diagnostics: " + stage);
      return 1;
    }
  }
}
