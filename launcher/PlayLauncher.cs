using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Windows.Forms;

[assembly: AssemblyTitle("Play Robo Soccer")]
[assembly: AssemblyDescription("Launcher for Robo Soccer 3D Simulator")]
[assembly: AssemblyProduct("Robo Soccer 3D Simulator")]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyFileVersion("1.0.0.0")]

namespace RoboSoccerLauncher
{
    internal static class Program
    {
        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool AllocConsole();

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool FreeConsole();

        private struct PythonSpec
        {
            public string FileName;
            public string PrefixArgs;
            public string DisplayName;
        }

        [STAThread]
        private static int Main()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string runPy = Path.Combine(baseDir, "run.py");

            if (!File.Exists(runPy))
            {
                MessageBox.Show(
                    "Could not find run.py next to Play Robo Soccer.exe.\n\n" +
                    "Make sure you keep Play Robo Soccer.exe inside the Robo Soccer project folder.",
                    "Robo Soccer 3D Simulator",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }

            string venvDir = Path.Combine(baseDir, ".venv");
            string venvPython = Path.Combine(venvDir, "Scripts", "python.exe");

            if (!IsVenvReadyFast(venvDir, venvPython))
            {
                if (!RunFirstTimeSetup(baseDir, venvDir, venvPython))
                {
                    return 1;
                }
            }

            return LaunchGame(baseDir, venvPython, runPy);
        }

        private static bool IsVenvReadyFast(string venvDir, string venvPython)
        {
            if (!File.Exists(venvPython))
            {
                return false;
            }

            // Detect a moved or copied .venv whose base Python installation is missing
            string cfgPath = Path.Combine(venvDir, "pyvenv.cfg");
            if (File.Exists(cfgPath))
            {
                try
                {
                    foreach (string raw in File.ReadAllLines(cfgPath))
                    {
                        string line = raw.Trim();
                        if (line.StartsWith("home", StringComparison.OrdinalIgnoreCase))
                        {
                            int eq = line.IndexOf('=');
                            if (eq > 0)
                            {
                                string homeDir = line.Substring(eq + 1).Trim();
                                if (!Directory.Exists(homeDir))
                                {
                                    return false;
                                }
                            }
                            break;
                        }
                    }
                }
                catch
                {
                    return false;
                }
            }

            string sitePackages = Path.Combine(venvDir, "Lib", "site-packages");
            return
                Directory.Exists(Path.Combine(sitePackages, "panda3d")) &&
                Directory.Exists(Path.Combine(sitePackages, "direct")) &&
                Directory.Exists(Path.Combine(sitePackages, "numpy")) &&
                Directory.Exists(Path.Combine(sitePackages, "PIL"));
        }

        private static bool IsSupportedPython(string fileName, string prefixArgs, string workDir)
        {
            string args = string.IsNullOrEmpty(prefixArgs)
                ? "--version"
                : prefixArgs + " --version";
            string output;
            int code = RunSilent(fileName, args, workDir, out output);
            if (code != 0 || string.IsNullOrWhiteSpace(output))
            {
                return false;
            }
            Match m = Regex.Match(output, @"Python\s+(\d+)\.(\d+)");
            if (!m.Success)
            {
                return false;
            }
            int major = int.Parse(m.Groups[1].Value);
            int minor = int.Parse(m.Groups[2].Value);
            return major == 3 && minor >= 10 && minor <= 13;
        }

        private static bool RunFirstTimeSetup(string baseDir, string venvDir, string venvPython)
        {
            AllocConsole();
            StreamWriter stdout = null;
            StreamWriter stderr = null;
            StreamReader stdin = null;
            try
            {
                stdout = new StreamWriter(Console.OpenStandardOutput()) { AutoFlush = true };
                stderr = new StreamWriter(Console.OpenStandardError()) { AutoFlush = true };
                stdin = new StreamReader(Console.OpenStandardInput());
                Console.SetOut(stdout);
                Console.SetError(stderr);
                Console.SetIn(stdin);
                Console.Title = "Robo Soccer 3D Simulator - First-Time Setup";

                Console.WriteLine("==================================================");
                Console.WriteLine("  Robo Soccer 3D Simulator - First-Time Setup");
                Console.WriteLine("==================================================");
                Console.WriteLine();

                // Recreate .venv if it is missing, broken, moved, or built with an unsupported Python version
                bool needCreateVenv = !File.Exists(venvPython) || !IsSupportedPython(venvPython, "", baseDir);
                if (needCreateVenv)
                {
                    if (Directory.Exists(venvDir))
                    {
                        Console.WriteLine("Existing .venv is broken or uses an unsupported Python version. Rebuilding...");
                        try
                        {
                            Directory.Delete(venvDir, true);
                        }
                        catch (Exception ex)
                        {
                            Console.WriteLine("[ERROR] Could not remove old .venv folder: " + ex.Message);
                            Console.WriteLine("Please delete the .venv folder manually and run Play Robo Soccer.exe again.");
                            WaitBeforeClose();
                            return false;
                        }
                    }

                    PythonSpec? py = FindSystemPython(baseDir);
                    if (!py.HasValue)
                    {
                        Console.WriteLine("[ERROR] Compatible Python (3.10 - 3.13) was not found on this PC.");
                        Console.WriteLine();
                        Console.WriteLine("Please install Python 3.10 - 3.13 from https://www.python.org/downloads/");
                        Console.WriteLine("and check \"Add python.exe to PATH\" during installation,");
                        Console.WriteLine("then double-click Play Robo Soccer.exe again.");
                        WaitBeforeClose();
                        return false;
                    }

                    Console.WriteLine("Using " + py.Value.DisplayName + " to create virtual environment...");
                    string venvArgs = string.IsNullOrEmpty(py.Value.PrefixArgs)
                        ? "-m venv .venv"
                        : py.Value.PrefixArgs + " -m venv .venv";

                    if (RunInherited(py.Value.FileName, venvArgs, baseDir) != 0 || !File.Exists(venvPython))
                    {
                        Console.WriteLine();
                        Console.WriteLine("[ERROR] Failed to create .venv.");
                        WaitBeforeClose();
                        return false;
                    }
                }

                string dummy;
                if (RunSilent(venvPython, "-c \"import direct, panda3d, numpy, PIL\"", baseDir, out dummy) != 0)
                {
                    Console.WriteLine("Installing required packages: panda3d, numpy, pillow...");
                    Console.WriteLine("This only happens once and may take a minute.");
                    Console.WriteLine();

                    string reqPath = Path.Combine(baseDir, "requirements.txt");
                    string pipArgs = File.Exists(reqPath)
                        ? "-m pip install -r \"" + reqPath + "\""
                        : "-m pip install panda3d numpy pillow";

                    if (RunInherited(venvPython, pipArgs, baseDir) != 0)
                    {
                        Console.WriteLine();
                        Console.WriteLine("[ERROR] Package installation failed.");
                        Console.WriteLine("Make sure you have internet access and Python 3.10 - 3.13 installed.");
                        WaitBeforeClose();
                        return false;
                    }

                    if (RunSilent(venvPython, "-c \"import direct, panda3d, numpy, PIL\"", baseDir, out dummy) != 0)
                    {
                        Console.WriteLine();
                        Console.WriteLine("[ERROR] Installed packages could not be imported.");
                        WaitBeforeClose();
                        return false;
                    }
                }

                Console.WriteLine();
                Console.WriteLine("Setup complete! Launching Robo Soccer 3D Simulator...");
                return true;
            }
            finally
            {
                if (stdout != null) try { stdout.Dispose(); } catch { }
                if (stderr != null) try { stderr.Dispose(); } catch { }
                if (stdin != null) try { stdin.Dispose(); } catch { }
                FreeConsole();
            }
        }

        private static PythonSpec? FindSystemPython(string baseDir)
        {
            PythonSpec[] candidates = new[]
            {
                new PythonSpec { FileName = "py", PrefixArgs = "-3.13", DisplayName = "py -3.13" },
                new PythonSpec { FileName = "py", PrefixArgs = "-3.12", DisplayName = "py -3.12" },
                new PythonSpec { FileName = "py", PrefixArgs = "-3.11", DisplayName = "py -3.11" },
                new PythonSpec { FileName = "py", PrefixArgs = "-3.10", DisplayName = "py -3.10" },
                new PythonSpec { FileName = "py", PrefixArgs = "-3", DisplayName = "py -3" },
                new PythonSpec { FileName = "python", PrefixArgs = "", DisplayName = "python" }
            };

            foreach (PythonSpec candidate in candidates)
            {
                if (IsSupportedPython(candidate.FileName, candidate.PrefixArgs, baseDir))
                {
                    return candidate;
                }
            }

            // Fallback: check standard per-user Windows Python install folders when not on PATH
            string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            if (!string.IsNullOrEmpty(localAppData))
            {
                string[] versions = new[] { "Python313", "Python312", "Python311", "Python310" };
                foreach (string ver in versions)
                {
                    string exePath = Path.Combine(localAppData, "Programs", "Python", ver, "python.exe");
                    if (File.Exists(exePath) && IsSupportedPython(exePath, "", baseDir))
                    {
                        return new PythonSpec { FileName = exePath, PrefixArgs = "", DisplayName = ver };
                    }
                }
            }
            return null;
        }

        private static int RunSilent(string fileName, string arguments, string workDir, out string combinedOutput)
        {
            combinedOutput = "";
            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = fileName,
                    Arguments = arguments,
                    WorkingDirectory = workDir,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true
                };
                var errBuf = new StringBuilder();
                using (Process proc = Process.Start(psi))
                {
                    if (proc == null) return -1;
                    // Drain stderr asynchronously while reading stdout to prevent OS pipe deadlocks
                    proc.ErrorDataReceived += (s, e) =>
                    {
                        if (e.Data != null && errBuf.Length < 4096)
                        {
                            errBuf.AppendLine(e.Data);
                        }
                    };
                    proc.BeginErrorReadLine();
                    string outText = proc.StandardOutput.ReadToEnd();
                    proc.WaitForExit();
                    combinedOutput = (outText + "\n" + errBuf.ToString()).Trim();
                    return proc.ExitCode;
                }
            }
            catch
            {
                return -1;
            }
        }

        private static int RunInherited(string fileName, string arguments, string workDir)
        {
            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = fileName,
                    Arguments = arguments,
                    WorkingDirectory = workDir,
                    UseShellExecute = false,
                    CreateNoWindow = false
                };
                using (Process proc = Process.Start(psi))
                {
                    if (proc == null) return -1;
                    proc.WaitForExit();
                    return proc.ExitCode;
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine("[ERROR] " + ex.Message);
                return -1;
            }
        }

        private static void WaitBeforeClose()
        {
            Console.WriteLine();
            Console.Write("Press any key to close...");
            try
            {
                Console.ReadKey(true);
            }
            catch
            {
                Console.ReadLine();
            }
        }

        private static int LaunchGame(string baseDir, string venvPython, string runPy)
        {
            var psi = new ProcessStartInfo
            {
                FileName = venvPython,
                Arguments = "\"" + runPy + "\"",
                WorkingDirectory = baseDir,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardError = true
            };
            psi.EnvironmentVariables["PYTHONUTF8"] = "1";

            try
            {
                var errTail = new StringBuilder();
                using (Process proc = Process.Start(psi))
                {
                    if (proc == null)
                    {
                        return 1;
                    }
                    // Keep only a bounded rolling stderr tail in memory across long game sessions
                    proc.ErrorDataReceived += (s, e) =>
                    {
                        if (e.Data == null) return;
                        lock (errTail)
                        {
                            errTail.AppendLine(e.Data);
                            if (errTail.Length > 4096)
                            {
                                errTail.Remove(0, errTail.Length - 2048);
                            }
                        }
                    };
                    proc.BeginErrorReadLine();
                    proc.WaitForExit();
                    if (proc.ExitCode != 0)
                    {
                        string details;
                        lock (errTail)
                        {
                            details = errTail.ToString().Trim();
                        }
                        if (string.IsNullOrWhiteSpace(details))
                        {
                            details = "The simulator exited with code " + proc.ExitCode + ".";
                        }
                        if (details.Length > 1200)
                        {
                            details = details.Substring(details.Length - 1200);
                        }
                        MessageBox.Show(
                            "Robo Soccer 3D Simulator stopped unexpectedly:\n\n" + details,
                            "Robo Soccer 3D Simulator",
                            MessageBoxButtons.OK,
                            MessageBoxIcon.Error
                        );
                        return proc.ExitCode;
                    }
                }
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    "Failed to launch Robo Soccer 3D Simulator:\n\n" + ex.Message,
                    "Robo Soccer 3D Simulator",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }

            return 0;
        }
    }
}
