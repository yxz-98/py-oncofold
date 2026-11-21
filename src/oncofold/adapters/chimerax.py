"""ChimeraX adapters."""

import json
import re
import shutil
import socket
import subprocess
import sys
import time
from functools import cache
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
from warnings import warn

INSTALL_MSG = (
    "OncoFold requires ChimeraX to be installed separately.\n"
    "If not installed, you can install it from https://www.rbvi.ucsf.edu/chimerax/.\n"
)

LICENSE_MSG = (
    "OncoFold is not affiliated with, endorsed by, or associated with UCSF or ChimeraX.\n"
    "Install ChimeraX separately and use it under its own license.\n"
)


CHIMERAX_MACOS_BUNDLE = "edu.ucsf.cgl.ChimeraX"
CHIMERAX_LINUX_EXECUTABLE = ["chimerax", "ChimeraX", "chimerax-daily"]
CHIMERAX_WINDOWS_EXECUTABLE = ["chimerax.exe", "ChimeraX.exe"]

# ChimeraX versions
OFFSCREEN_CAMERA_VERSION = (1, 13)  # Linux only for `camera` command to work offscreen


SAVE_CMD = 'set bgColor white; save "{out_path}" {size} supersample 3 transparentBackground true'
SAVE_SIZE = "width 5000 height 5000"


def render_structure(
    cmds: list[str],
    path: Path | None = None,
    out: str | Path | None = None,
    headless: bool = True,
    interactive: bool = False,
    port: int = 10000,
    pixel_size: float | None = None,
) -> Path | None:
    """Render structure in ChimeraX and save a screenshot.

    Works on platforms ChimeraX supports. ChimeraX must be installed separately.
    Newest version of ChimeraX is used if multiple installations are found.

    Args:
        cmds: List of ChimeraX commands to execute.
        path: ChimeraX executable path to override the default search.
        out: Save a screenshot of the rendered structure to this path. Default is None.
        headless: If True, run ChimeraX headless. If False, launch ChimeraX in GUI mode.
            Note: ChimeraX headless mode is ONLY supported on Linux and
            thus ignored on other platforms. Older versions of ChimeraX before
            `OFFSCREEN_CAMERA_VERSION` might still not work offscreen.
        interactive: Launch ChimeraX with the ability to interact with it via REST API.
            Setting `interactive` to `True` overrides the `headless` as `False`
            and ignores the `out` parameter.
            Use `send_cmds` to send commands and save screenshots.
        port: Port to use for interactive mode. Default is 10000.
        pixel_size: Screenshot pixel size in angstroms, instead of 5000x5000 pixels.

    Returns:
        Path to the requested screenshot location if `out` is set, otherwise None.
    """
    if path is not None and not path.exists():
        raise FileNotFoundError("ChimeraX executable not found.\n" + INSTALL_MSG + LICENSE_MSG)

    binary: str | None = None
    win_flags = 0
    try:
        if path is not None:
            binary = str(path)
        else:
            found: list[str] = []
            if sys.platform == "darwin":
                lookup = subprocess.run(
                    ["mdfind", f'kMDItemCFBundleIdentifier == "{CHIMERAX_MACOS_BUNDLE}"'],
                    capture_output=True,
                    text=True,
                )
                found = [
                    str(p)
                    for app in lookup.stdout.splitlines()
                    if (p := Path(app) / "Contents" / "MacOS" / "ChimeraX").exists()
                ]
            elif sys.platform == "linux":
                found = [p for c in CHIMERAX_LINUX_EXECUTABLE if (p := shutil.which(c))]
            elif sys.platform == "win32":
                found = [p for c in CHIMERAX_WINDOWS_EXECUTABLE if (p := shutil.which(c))]
                win_flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS

            binary = max(found, key=_version, default=None)

        if binary is None:
            raise FileNotFoundError(
                "ChimeraX executable not found.\n"
                "Try adding ChimeraX to PATH if it is installed "
                "or manually specify the path to the ChimeraX executable.\n"
                + INSTALL_MSG
                + LICENSE_MSG
            )
    except Exception as e:
        raise ValueError(
            "Unable to launch ChimeraX.\n"
            + INSTALL_MSG
            + LICENSE_MSG
            + f"\nOncoFold encountered an error: {e}"
        ) from e
    argv = [binary]

    # Headless mode arguments
    offscreen = headless and sys.platform == "linux" and not interactive
    camera = any(c.startswith("camera") for c in cmds)
    if offscreen and camera and _version(binary) < OFFSCREEN_CAMERA_VERSION:
        warn(
            "Fall back to on screen rendering for ChimeraX before version "
            f"{'.'.join(map(str, OFFSCREEN_CAMERA_VERSION))}.",
            stacklevel=2,
        )
        offscreen = False
    headless_args = ["--nogui", "--offscreen", "--silent"] if offscreen else ["--silent"]
    argv += headless_args

    # ChimeraX commands
    full_cmds = list(cmds)
    if interactive:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError as e:
                raise RuntimeError(f"Failed to bind port {port} to ChimeraX.") from e
        full_cmds.append(f"remotecontrol rest start port {port} json true")
    else:
        argv.append("--exit")
    if (out_path := (Path(out) if isinstance(out, str) else out)) is not None and not interactive:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        size = SAVE_SIZE if pixel_size is None else f"pixelSize {pixel_size}"
        full_cmds.append(SAVE_CMD.format(out_path=out_path, size=size))
    for c in full_cmds:
        argv.extend(["--cmd", c])

    # Run ChimeraX
    if interactive:
        subprocess.Popen(argv, start_new_session=True, creationflags=win_flags)
    else:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=180)
        if result.returncode != 0:
            raise RuntimeError(
                f"Failed to run ChimeraX (exit={result.returncode}).\n"
                f"stderr:\n{result.stderr.strip()}"
            )
        if out_path is not None and not out_path.exists():
            raise RuntimeError(f"Failed to save structure screenshot to {out_path}.")

    return out_path


def send_cmds(
    cmds: list[str],
    out: str | Path | None = None,
    port: int = 10000,
    wait: int = 5,
    retry: int = 2,
    close: bool = True,
) -> Path | None:
    """Send commands to ChimeraX via REST API.

    This only works if ChimeraX is running in interactive mode.

    Args:
        cmds: List of ChimeraX commands to execute.
        out: Save a screenshot of the rendered structure to this path. Default is None.
        port: Port to use for interactive mode. Default is 10000.
        wait: Seconds to wait before retrying a command ChimeraX did not answer.
            This allows ChimeraX to initialize.
        retry: Number of times to retry a command if ChimeraX did not answer.
        close: Close ChimeraX after sending commands. Default is True.

    Returns:
        Path to the requested screenshot location if `out` is set, otherwise None.
    """
    exit_url = f"http://127.0.0.1:{port}/run?command=exit"

    full_cmds = list(cmds)
    if (out_path := (Path(out) if isinstance(out, str) else out)) is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        full_cmds.append(SAVE_CMD.format(out_path=out_path, size=SAVE_SIZE))

    for i in range(retry + 1):
        try:
            time.sleep(wait)
            for c in full_cmds:
                url = f"http://127.0.0.1:{port}/run?command={quote(c)}"

                with urlopen(url, timeout=120) as response:
                    reply = json.load(response)
                    if reply["error"] is not None:
                        raise RuntimeError(
                            f"ChimeraX {reply['error']['type']}: {reply['error']['message']}"
                        )
            break
        except Exception as e:
            if i >= retry:
                try:
                    with urlopen(exit_url, timeout=120):
                        pass
                finally:
                    raise RuntimeError(f"Failed to send command to ChimeraX: {e}") from e
            continue

    if close:
        with urlopen(exit_url, timeout=120):
            pass

    if out_path is not None and not out_path.exists():
        raise RuntimeError(f"Failed to save structure screenshot to {out_path}.")

    return out_path


@cache
def _version(binary: str) -> tuple[int, int]:
    """Get ChimeraX version in (major, minor) format.

    Returns (0, 0) if unreadable.
    """
    result = subprocess.run([binary, "--version"], capture_output=True, text=True)
    match = re.search(r"version: (\d+)\.(\d+)", result.stdout + result.stderr)

    return (int(match[1]), int(match[2])) if match else (0, 0)
