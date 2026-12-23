using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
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

            string venvPython = Path.Combine(baseDir, ".venv", "Scripts", "python.exe");
            string sitePackages = Path.Combine(baseDir, ".venv", "Lib", "site-packages");
            bool depsReady =
                File.Exists(venvPython) &&
                Directory.Exists(Path.Combine(sitePackages, "panda3d")) &&
                Directory.Exists(Path.Combine(sitePackages, "direct")) &&
                Directory.Exists(Path.Combine(sitePackages, "numpy")) &&
                Directory.Exists(Path.Combine(sitePackages, "PIL"));

            if (!depsReady)
            {
                if (!RunFirstTimeSetup(baseDir, venvPython))
                {
                    return 1;
                }
            }

            return LaunchGame(baseDir, venvPython, runPy);
        }

        private static bool RunFirstTimeSetup(string baseDir, string venvPython)
        {
            AllocConsole();
            try
            {
                var stdout = new StreamWriter(Console.OpenStandardOutput()) { AutoFlush = true };
                var stderr = new StreamWriter(Console.OpenStandardError()) { AutoFlush = true };
                var stdin = new StreamReader(Console.OpenStandardInput());
                Console.SetOut(stdout);
                Console.SetError(stderr);
                Console.SetIn(stdin);
                Console.Title = "Robo Soccer 3D Simulator - First-Time Setup";

                Console.WriteLine("==================================================");
                Console.WriteLine("  Robo Soccer 3D Simulator - First-Time Setup");
                Console.WriteLine("==================================================");
                Console.WriteLine();

                if (!File.Exists(venvPython))
                {
                    PythonSpec? py = FindSystemPython(baseDir);
                    if (!py.HasValue)
                    {
                        Console.WriteLine("[ERROR] Python was not found on this PC.");
                        Console.WriteLine();
                        Console.WriteLine("Please install Python 3.11 - 3.13 from https://www.python.org/downloads/");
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

                if (RunSilent(venvPython, "-c \"import direct, panda3d, numpy, PIL\"", baseDir) != 0)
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

                    if (RunSilent(venvPython, "-c \"import direct, panda3d, numpy, PIL\"", baseDir) != 0)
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
                string args = string.IsNullOrEmpty(candidate.PrefixArgs)
                    ? "--version"
                    : candidate.PrefixArgs + " --version";
                if (RunSilent(candidate.FileName, args, baseDir) == 0)
                {
                    return candidate;
                }
            }
            return null;
        }

        private static int RunSilent(string fileName, string arguments, string workDir)
        {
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
                using (Process proc = Process.Start(psi))
                {
                    if (proc == null) return -1;
                    proc.StandardOutput.ReadToEnd();
                    proc.StandardError.ReadToEnd();
                    proc.WaitForExit();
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

            try
            {
                using (Process proc = Process.Start(psi))
                {
                    if (proc == null)
                    {
                        return 1;
                    }
                    string stderr = proc.StandardError.ReadToEnd();
                    proc.WaitForExit();
                    if (proc.ExitCode != 0)
                    {
                        string details = string.IsNullOrWhiteSpace(stderr)
                            ? "The simulator exited with code " + proc.ExitCode + "."
                            : stderr.Trim();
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
