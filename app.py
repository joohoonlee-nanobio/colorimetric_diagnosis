from __future__ import annotations

import subprocess
import sys
import time
import os
import json
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from urllib.parse import quote


ROOT = Path(__file__).resolve().parent
STREAMLIT_APP = ROOT / "streamlit_app.py"
STREAMLIT_URL = "http://localhost:8501"
HEALTH_URL = f"{STREAMLIT_URL}/_stcore/health"
CONFIG_PATH = ROOT / "config.json"
WINDOWS_VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
POSIX_VENV_PYTHON = ROOT / ".venv" / "bin" / "python"

streamlit_process: subprocess.Popen | None = None
streamlit_stdout = None
streamlit_stderr = None


def project_data_root() -> Path:
    if CONFIG_PATH.exists():
        try:
            configured = json.loads(CONFIG_PATH.read_text(encoding="utf-8")).get("PROJECT_DATA_PATH", "")
        except json.JSONDecodeError:
            configured = ""
        if configured:
            path = Path(configured)
            return path if path.is_absolute() else ROOT / path
    return ROOT / "project_data"


def report_dir() -> Path:
    path = project_data_root() / "outputs" / "reports"
    path.mkdir(parents=True, exist_ok=True)
    return path


def launcher_python() -> Path:
    if WINDOWS_VENV_PYTHON.exists():
        return WINDOWS_VENV_PYTHON
    if POSIX_VENV_PYTHON.exists():
        return POSIX_VENV_PYTHON
    return Path(sys.executable)


def streamlit_log_paths() -> tuple[Path, Path]:
    logs = report_dir()
    return logs / "launcher_streamlit_stdout.log", logs / "launcher_streamlit_stderr.log"


def server_responding(timeout: float = 0.7) -> bool:
    for url in (HEALTH_URL, STREAMLIT_URL):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return response.status < 500
        except (urllib.error.URLError, TimeoutError, OSError):
            continue
    return False


def process_running() -> bool:
    return streamlit_process is not None and streamlit_process.poll() is None


def app_running() -> bool:
    return process_running() or server_responding()


def streamlit_command() -> list[str]:
    return [
        str(launcher_python()),
        "-m",
        "streamlit",
        "run",
        str(STREAMLIT_APP),
        "--server.port",
        "8501",
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]


def browser_url() -> str:
    page = os.environ.get("MALARIA_APP_PAGE", "").strip()
    if page:
        return f"{STREAMLIT_URL}/?page={quote(page)}"
    return STREAMLIT_URL


def close_log_handles() -> None:
    global streamlit_stdout, streamlit_stderr
    for handle in (streamlit_stdout, streamlit_stderr):
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass
    streamlit_stdout = None
    streamlit_stderr = None


def last_log_lines(path: Path, n_lines: int = 8) -> str:
    if not path.exists():
        return ""
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n_lines:])
    except OSError:
        return ""


def launch_tkinter() -> None:
    import tkinter as tk
    from tkinter import messagebox

    root = tk.Tk()
    root.title("Cas12a Colorimetric Strip App Launcher")
    root.geometry("520x330")
    root.resizable(False, False)

    status_var = tk.StringVar(value="Checking app status...")
    command_var = tk.StringVar(value=" ".join(streamlit_command()))

    def set_status(message: str) -> None:
        status_var.set(message)

    def refresh_status() -> None:
        if process_running():
            set_status(f"Streamlit process is running at {STREAMLIT_URL}")
        elif server_responding():
            set_status(f"A Streamlit server is already reachable at {STREAMLIT_URL}")
        else:
            set_status("Streamlit server is not running.")

    def start_app() -> None:
        global streamlit_process, streamlit_stdout, streamlit_stderr
        if process_running():
            set_status(f"App is already running at {STREAMLIT_URL}")
            webbrowser.open(STREAMLIT_URL)
            return
        if server_responding():
            set_status(f"App is already reachable at {STREAMLIT_URL}")
            webbrowser.open(STREAMLIT_URL)
            return

        creationflags = 0
        if sys.platform.startswith("win"):
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

        try:
            stdout_path, stderr_path = streamlit_log_paths()
            close_log_handles()
            streamlit_stdout = stdout_path.open("w", encoding="utf-8")
            streamlit_stderr = stderr_path.open("w", encoding="utf-8")
            streamlit_process = subprocess.Popen(
                streamlit_command(),
                cwd=ROOT,
                env={
                    **os.environ,
                    "PATH": f"{launcher_python().parent}{os.pathsep}{os.environ.get('PATH', '')}",
                    "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
                },
                stdout=streamlit_stdout,
                stderr=streamlit_stderr,
                creationflags=creationflags,
            )
        except OSError as exc:
            set_status(f"Could not start Streamlit: {exc}")
            close_log_handles()
            return

        set_status("Starting Streamlit...")
        root.update_idletasks()
        for _ in range(60):
            time.sleep(0.5)
            root.update_idletasks()
            if server_responding(timeout=0.4):
                webbrowser.open(browser_url())
                refresh_status()
                return
            if streamlit_process.poll() is not None:
                stderr_tail = last_log_lines(streamlit_log_paths()[1])
                close_log_handles()
                set_status(f"Streamlit exited early. Check launcher_streamlit_stderr.log. {stderr_tail}")
                return
        webbrowser.open(browser_url())
        refresh_status()

    def stop_app() -> None:
        global streamlit_process
        if not process_running():
            set_status("No launcher-owned Streamlit process is running.")
            return

        set_status("Stopping Streamlit process...")
        streamlit_process.terminate()
        try:
            streamlit_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            streamlit_process.kill()
            streamlit_process.wait(timeout=5)
        streamlit_process = None
        close_log_handles()
        refresh_status()

    def open_browser() -> None:
        webbrowser.open(browser_url())
        refresh_status()

    def exit_launcher() -> None:
        if process_running():
            should_stop = messagebox.askyesno(
                "Exit Launcher",
                "Stop the Streamlit server before exiting the launcher?",
            )
            if should_stop:
                stop_app()
        root.destroy()

    frame = tk.Frame(root, padx=22, pady=18)
    frame.pack(fill="both", expand=True)

    title = tk.Label(
        frame,
        text="ML-Assisted Cas12a Colorimetric Strip Analysis",
        font=("Segoe UI", 13, "bold"),
        anchor="w",
        justify="left",
    )
    title.pack(fill="x", pady=(0, 8))

    subtitle = tk.Label(
        frame,
        text="Local launcher for the Streamlit workflow dashboard.",
        font=("Segoe UI", 10),
        anchor="w",
        justify="left",
    )
    subtitle.pack(fill="x", pady=(0, 14))

    status_label = tk.Label(
        frame,
        textvariable=status_var,
        relief="sunken",
        anchor="w",
        justify="left",
        padx=8,
        pady=7,
        wraplength=455,
    )
    status_label.pack(fill="x", pady=(0, 14))

    button_frame = tk.Frame(frame)
    button_frame.pack(fill="x")

    buttons = [
        ("Start App", start_app),
        ("Stop App", stop_app),
        ("Open Browser", open_browser),
        ("Show App Status", refresh_status),
        ("Exit Launcher", exit_launcher),
    ]
    for idx, (label, command) in enumerate(buttons):
        button = tk.Button(button_frame, text=label, command=command, width=18)
        button.grid(row=idx // 2, column=idx % 2, padx=5, pady=5, sticky="ew")
    button_frame.columnconfigure(0, weight=1)
    button_frame.columnconfigure(1, weight=1)

    command_label = tk.Label(
        frame,
        textvariable=command_var,
        font=("Consolas", 8),
        fg="#555555",
        wraplength=455,
        justify="left",
        anchor="w",
    )
    command_label.pack(fill="x", pady=(14, 0))

    root.protocol("WM_DELETE_WINDOW", exit_launcher)
    refresh_status()
    root.mainloop()


def print_fallback_instructions(exc: Exception) -> None:
    print(f"Tkinter launcher is not available: {exc}")
    print("Use one of these fallback commands from the project directory:")
    print("  run_app.bat     # Windows")
    print("  ./run_app.sh    # Mac/Linux")
    print(f"Then open {STREAMLIT_URL}")


def main() -> None:
    try:
        launch_tkinter()
    except Exception as exc:
        if exc.__class__.__module__.startswith("tkinter") or exc.__class__.__name__ in {"TclError", "ImportError"}:
            print_fallback_instructions(exc)
            return
        raise


if __name__ == "__main__":
    main()
