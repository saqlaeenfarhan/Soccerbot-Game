using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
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
        [STAThread]
        private static int Main()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string runPy = Path.Combine(baseDir, "run.py");
            string playBat = Path.Combine(baseDir, "play.bat");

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
                if (!File.Exists(playBat))
                {
                    MessageBox.Show(
                        "First-time setup requires play.bat, which was not found in this folder.",
                        "Robo Soccer 3D Simulator",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error
                    );
                    return 1;
                }

                // Visible console for first-time venv + pip setup via play.bat
                var setupPsi = new ProcessStartInfo
                {
                    FileName = "cmd.exe",
                    Arguments = "/c \"\"" + playBat + "\"\"",
                    WorkingDirectory = baseDir,
                    UseShellExecute = true
                };
                Process.Start(setupPsi);
                return 0;
            }

            // Environment already ready: launch cleanly without a black console window,
            // while still catching any startup crash and showing a helpful dialog.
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
