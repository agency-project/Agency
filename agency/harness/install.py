"""Install the pinned harness CLIs into Agency's own directory.

``agency install-harnesses`` downloads the versions of ``[tool.agency.harnesses]``
(``harness/pins.py``) into ``<harness_home()>/<harness>-<version>``, checks them
against the digest their publisher lists where there is one, and runs
``--version`` on the result. No Node.js and no shell installer is involved: each
harness is a self-contained Linux x86-64 executable, fetched from the same place
as its vendor's own installer fetches it.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from .pins import (
    binary_relpath,
    harness_home,
    harness_pins,
    host_target,
    install_dir,
    managed_binary,
    reports_version,
)

_NPM = "https://registry.npmjs.org"
_KIMI = "https://code.kimi.com/kimi-code/binaries"
_GROK = "https://x.ai/cli"
_ANTIGRAVITY = "https://storage.googleapis.com/antigravity-public/antigravity-cli"
# Antigravity's release manifest
# (https://antigravity-cli-auto-updater-974169037036.us-central1.run.app/manifests/linux_amd64.json)
# names only the latest build, so each pinned version records its build path
# and the SHA-512 that manifest published for it.
_ANTIGRAVITY_ASSETS = {
    ("linux", "x64"): "linux-x64/cli_linux_x64.tar.gz",
    ("linux", "arm64"): "linux-arm/cli_linux_arm64.tar.gz",
    ("darwin", "arm64"): "darwin-arm/cli_mac_arm64.tar.gz",
    ("darwin", "x64"): "darwin-x64/cli_mac_x64.tar.gz",
}
_ANTIGRAVITY_BUILDS = {
    "1.5.9": (
        "1.5.9-4515810895593472",
        {
            ("linux", "x64"): (
                "d01eb13ba7750eed18907f1ae8860864371e0ad9064415e8d033d22b4bd7b9b4"
                "e4c7f962058520b452d67db1c33163d9a889d55a7dffa159596ec6cd91a87b79"
            ),
            ("linux", "arm64"): (
                "16c632a09b81f598f7652bc11180861f9d2ee4408ffa161dadc83b2010de7a9c"
                "d055e97b4b46cd01903e35c0e8bf21d8262462ba7c5f168cc6dada9ac3d522c0"
            ),
            ("darwin", "arm64"): (
                "690cd6a5a5fdb23564fb1b14f7f6ae368fa3636b7630f56c574a6dfc0e2791a0"
                "e5b93d6515be1650c8a268cfb28440e1b9cbaa1c5b85aa762ab25b51c1fccda5"
            ),
            ("darwin", "x64"): (
                "5f3fd16127de1229bd978509649b0d77b602796292f465ab0e001edd141e902b"
                "4b9759991f744cde3264b892f7299eafca6fbae619eca8db24b985d7db40f25e"
            ),
        },
    ),
}
_PYPI = "https://pypi.org/pypi"
_CHUNK = 1 << 20
_UNIX_TARGETS = (("linux", "x64"), ("linux", "arm64"), ("darwin", "arm64"), ("darwin", "x64"))
_SUPPORTED_TARGETS = {
    "antigravity": _UNIX_TARGETS,
    "claude_code": _UNIX_TARGETS,
    "codex": _UNIX_TARGETS,
    "grok": _UNIX_TARGETS,
    "kimi": _UNIX_TARGETS,
    "opencode": _UNIX_TARGETS,
}
_GROK_PLATFORMS = {
    ("linux", "x64"): "linux-x86_64",
    ("linux", "arm64"): "linux-aarch64",
    ("darwin", "arm64"): "macos-aarch64",
    ("darwin", "x64"): "macos-x86_64",
}


def _current_target() -> "tuple[str, str]":
    target = host_target()
    if target is None:
        raise RuntimeError(
            f"Agency's harness installer does not support {platform.system()} {platform.machine()} "
            "(supported: Linux and macOS on x86-64 and ARM64)"
        )
    return target


def _fetch(url: str, destination: Path, digest=None) -> None:
    """Stream *url* to *destination*; *digest* is a hashlib object to feed."""
    with urllib.request.urlopen(url, timeout=60) as response, open(destination, "wb") as out:
        while chunk := response.read(_CHUNK):
            out.write(chunk)
            if digest is not None:
                digest.update(chunk)


def _fetch_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def _extract(archive: Path, destination: Path) -> None:
    with tarfile.open(archive) as tar:
        tar.extractall(destination, filter="data")


def _npm(package: str, version: str, work: Path, destination: Path) -> None:
    """A package of the npm registry, checked against its published integrity."""
    metadata = _fetch_json(f"{_NPM}/{package.replace('/', '%2f')}/{version}")
    algorithm, expected = metadata["dist"]["integrity"].split("-", 1)
    digest = hashlib.new(algorithm)
    archive = work / "package.tgz"
    _fetch(metadata["dist"]["tarball"], archive, digest)
    if base64.b64encode(digest.digest()).decode() != expected:
        raise RuntimeError(f"{package}@{version}: the download does not match its integrity")
    _extract(archive, destination)


def _has_avx2(target: "tuple[str, str]") -> bool:
    if target == ("linux", "x64"):
        try:
            return " avx2" in Path("/proc/cpuinfo").read_text()
        except OSError:
            return True
    if target == ("darwin", "x64"):
        try:
            run = subprocess.run(
                ["sysctl", "-n", "hw.optional.avx2_0"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return run.stdout.strip() == "1" if run.returncode == 0 else True
        except (OSError, subprocess.SubprocessError):
            return True
    return True


def _opencode_package(target: "tuple[str, str] | None" = None) -> str:
    # OpenCode's own installer picks the baseline build for an x64 CPU without AVX2.
    os_name, arch = target or _current_target()
    if arch == "arm64":
        return f"opencode-{os_name}-arm64"
    return (
        f"opencode-{os_name}-x64"
        if _has_avx2((os_name, arch))
        else f"opencode-{os_name}-x64-baseline"
    )


def _install_claude_code(version: str, work: Path, destination: Path) -> None:
    os_name, arch = _current_target()
    _npm(f"@anthropic-ai/claude-code-{os_name}-{arch}", version, work, destination)


def _install_codex(version: str, work: Path, destination: Path) -> None:
    os_name, arch = _current_target()
    _npm("@openai/codex", f"{version}-{os_name}-{arch}", work, destination)


def _install_opencode(version: str, work: Path, destination: Path) -> None:
    _npm(_opencode_package(_current_target()), version, work, destination)


def _install_kimi(version: str, work: Path, destination: Path) -> None:
    target = _current_target()
    platform_key = f"{target[0]}-{target[1]}"
    manifest = _fetch_json(f"{_KIMI}/{version}/manifest.json")
    expected = manifest["platforms"][platform_key]["checksum"]
    archive = work / "kimi.tar.gz"
    _fetch(f"{_KIMI}/{version}/kimi-code-{platform_key}.tar.gz", archive)
    _extract(archive, destination)
    # The manifest's checksum is that of the executable, not of the archive.
    binary = destination / binary_relpath("kimi", target)
    if hashlib.sha256(binary.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"kimi {version}: the download does not match its manifest")


def _install_grok(version: str, work: Path, destination: Path) -> None:
    # Grok publishes no digest; the transport is HTTPS, as in its own installer.
    target = _current_target()
    archive = work / "grok.gz"
    _fetch(f"{_GROK}/grok-{version}-{_GROK_PLATFORMS[target]}.gz", archive)
    binary = destination / binary_relpath("grok", target)
    with gzip.open(archive) as source, open(binary, "wb") as out:
        shutil.copyfileobj(source, out)
    binary.chmod(0o755)


def _install_antigravity(version: str, work: Path, destination: Path) -> None:
    target = _current_target()
    if version not in _ANTIGRAVITY_BUILDS:
        raise RuntimeError(
            f"antigravity {version}: no recorded build; add it to _ANTIGRAVITY_BUILDS"
        )
    build, digests = _ANTIGRAVITY_BUILDS[version]
    expected = digests.get(target)
    asset = _ANTIGRAVITY_ASSETS.get(target)
    if expected is None or asset is None:
        raise RuntimeError(f"antigravity {version}: unsupported on {target[0]}-{target[1]}")
    digest = hashlib.sha512()
    archive = work / "agy.tar.gz"
    _fetch(f"{_ANTIGRAVITY}/{build}/{asset}", archive, digest)
    if digest.hexdigest() != expected:
        raise RuntimeError(f"antigravity {version}: the download does not match its manifest")
    with tarfile.open(archive) as tar:
        tar.extract("antigravity", destination, filter="data")


_INSTALLERS = {
    "antigravity": _install_antigravity,
    "claude_code": _install_claude_code,
    "codex": _install_codex,
    "grok": _install_grok,
    "kimi": _install_kimi,
    "opencode": _install_opencode,
}


def install_harness(harness: str, home: "Path | None" = None, *, force: bool = False) -> Path:
    """Install the pinned version of *harness*; returns its executable. An
    install that is already there, and reports its version, is left alone."""
    target = _current_target()
    version = harness_pins()[harness]
    if target not in _SUPPORTED_TARGETS.get(harness, ()):
        raise RuntimeError(f"{harness} {version} is not available for {target[0]}-{target[1]}")
    relpath = binary_relpath(harness, target)
    home = home or harness_home()
    if not force and (binary := managed_binary(harness, home)) is not None:
        if _reports_pinned_version(binary, version):
            return binary
    home.mkdir(parents=True, exist_ok=True)
    destination = install_dir(harness, home)
    with tempfile.TemporaryDirectory(prefix=f".{harness}-", dir=home) as work_dir:
        work = Path(work_dir)
        staged = work / "install"
        staged.mkdir()
        _INSTALLERS[harness](version, work, staged)
        binary = staged / relpath
        if not binary.is_file():
            raise RuntimeError(f"{harness} {version}: {relpath} is not in the download")
        binary.chmod(binary.stat().st_mode | 0o755)
        if not _reports_pinned_version(binary, version):
            raise RuntimeError(f"{harness} {version}: the installed binary reports another version")
        shutil.rmtree(destination, ignore_errors=True)
        os.replace(staged, destination)
    return destination / relpath


def _reports_pinned_version(binary: Path, version: str) -> bool:
    try:
        from .executable import _VERSION_PROBE_ENV

        run = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, **_VERSION_PROBE_ENV},
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return run.returncode == 0 and reports_version(run.stdout + run.stderr, version)


def install_harnesses(
    names: "list[str] | None" = None, home: "Path | None" = None, *, force: bool = False
) -> "dict[str, Path]":
    """Install *names* (default: every pinned harness supported on this platform)."""
    pins = harness_pins()
    explicit = bool(names)
    selected = list(names or pins)
    unknown = [name for name in selected if name not in _INSTALLERS or name not in pins]
    if unknown:
        raise ValueError(f"no pinned harness named {', '.join(unknown)}; known: {', '.join(pins)}")
    target = _current_target()
    installed = {}
    for name in selected:
        if not explicit and target not in _SUPPORTED_TARGETS[name]:
            print(
                f"skipping {name} {pins[name]} (not available for {target[0]}-{target[1]})",
                file=sys.stderr,
                flush=True,
            )
            continue
        print(f"{name} {pins[name]} ...", file=sys.stderr, flush=True)
        installed[name] = install_harness(name, home, force=force)
        print(f"  {installed[name]}", file=sys.stderr, flush=True)
    return installed
