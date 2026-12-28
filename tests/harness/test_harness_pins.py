import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from agency.configs.agconfig import agconfig, agentconfig, harnessadapterconfig
from agency.harness import executable, install, pins
from tests.product_space import EXTERNAL_HARNESSES

ROOT = Path(__file__).resolve().parents[2]
HARNESSES = sorted(EXTERNAL_HARNESSES)


def test_every_external_harness_is_pinned_and_installable():
    assert sorted(pins.harness_pins()) == HARNESSES
    assert sorted(pins.BINARY_RELPATH) == HARNESSES
    assert sorted(install._INSTALLERS) == HARNESSES


def test_ci_installs_the_pinned_versions_from_pyproject():
    workflow = (ROOT / ".github/workflows/tests.yml").read_text()
    assert "agency install-harnesses" in workflow
    assert not re.search(r"claude.ai/install|codex/install|opencode.ai/install|x.ai/cli", workflow)


@pytest.mark.parametrize(
    ("output", "version", "expected"),
    [
        ("codex-cli 0.147.0", "0.147.0", True),
        ("2.1.311 (Claude Code)", "2.1.311", True),
        ("grok 1.0.77 (2fe064390d07)", "1.0.77", True),
        ("1.19.5\n", "1.19.5", True),
        ("codex-cli 0.172.0", "0.172.0", True),
        ("grok 1.0.777", "1.0.77", False),
        ("grok 11.0.77", "1.0.77", False),
        ("grok 1.0.77.1", "1.0.77", False),
        ("codex-cli 0.147.0", "0.172.0", False),
        ("", "0.172.0", False),
    ],
)
def test_reports_version_names_exactly_the_pinned_version(output, version, expected):
    assert pins.reports_version(output, version) is expected


def test_managed_binary_needs_an_executable_file_at_the_pinned_version(tmp_path):
    assert pins.managed_binary("codex", tmp_path) is None
    binary = pins.install_dir("codex", tmp_path) / pins.BINARY_RELPATH["codex"]
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n")
    assert pins.managed_binary("codex", tmp_path) is None
    binary.chmod(0o755)
    assert pins.managed_binary("codex", tmp_path) == binary
    assert pins.install_dir("codex", tmp_path).name == f"codex-{pins.harness_pins()['codex']}"
    assert pins.managed_binary("native", tmp_path) is None


def test_home_defaults_to_dot_agency_and_can_be_moved(monkeypatch, tmp_path):
    monkeypatch.delenv(pins.HOME_ENV, raising=False)
    assert pins.harness_home() == Path.home() / ".agency" / "harnesses"
    monkeypatch.setenv(pins.HOME_ENV, str(tmp_path))
    assert pins.harness_home() == tmp_path


def _fake_installer(version_output):
    def installer(version, work, destination, target):
        binary = destination / pins.BINARY_RELPATH["grok"]
        binary.parent.mkdir(parents=True, exist_ok=True)
        binary.write_text(
            f"#!{sys.executable}\nprint({version_output.format(version=version)!r})\n"
        )

    return installer


def test_install_puts_the_pinned_version_where_agency_looks(monkeypatch, tmp_path):
    monkeypatch.setitem(install._INSTALLERS, "grok", _fake_installer("grok {version}"))
    monkeypatch.setattr(install.platform, "system", lambda: "Linux")
    monkeypatch.setattr(install.platform, "machine", lambda: "x86_64")
    binary = install.install_harness("grok", tmp_path)
    assert binary == pins.managed_binary("grok", tmp_path)
    assert pins.reports_version(
        install.subprocess.run([binary, "--version"], capture_output=True, text=True).stdout,
        pins.harness_pins()["grok"],
    )
    # Installed already: not fetched again, unless forced.
    calls = []

    def counting(version, work, destination, target):
        calls.append(version)
        _fake_installer("grok {version}")(version, work, destination, target)

    monkeypatch.setitem(install._INSTALLERS, "grok", counting)
    assert install.install_harness("grok", tmp_path) == binary
    assert calls == []
    assert install.install_harness("grok", tmp_path, force=True) == binary
    assert calls == [pins.harness_pins()["grok"]]


def test_install_refuses_a_binary_that_reports_another_version(monkeypatch, tmp_path):
    monkeypatch.setitem(install._INSTALLERS, "grok", _fake_installer("grok 0.0.1"))
    monkeypatch.setattr(install.platform, "system", lambda: "Linux")
    monkeypatch.setattr(install.platform, "machine", lambda: "x86_64")
    with pytest.raises(RuntimeError, match="another version"):
        install.install_harness("grok", tmp_path)
    assert pins.managed_binary("grok", tmp_path) is None
    assert not pins.install_dir("grok", tmp_path).exists()


def test_install_rejects_an_unknown_harness(tmp_path):
    with pytest.raises(ValueError, match="no pinned harness named nope"):
        install.install_harnesses(["nope"], tmp_path)


@pytest.mark.parametrize("harness", HARNESSES)
def test_a_binary_reporting_another_version_is_refused_for_every_harness(
    harness, monkeypatch, tmp_path
):
    binary = tmp_path / "cli"
    binary.write_text("x")
    binary.chmod(0o755)
    config = agconfig(agentconfig(harness=harness), harnessadapterconfig(binary_path=str(binary)))
    monkeypatch.setattr(
        executable.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout="9.9.9", stderr=""),
    )
    with pytest.raises(RuntimeError, match=f"expected {pins.harness_pins()[harness]}"):
        executable.prepare_harness_executable_local(harness, config)
    monkeypatch.setattr(
        executable.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(
            returncode=0, stdout=f"v {pins.harness_pins()[harness]}", stderr=""
        ),
    )
    assert executable.prepare_harness_executable_local(harness, config) == str(binary)


@pytest.mark.parametrize(
    ("system", "machine", "expected_target", "expected_codex"),
    [
        ("Linux", "x86_64", ("linux", "x64"), "package/vendor/x86_64-unknown-linux-musl/bin/codex"),
        (
            "Linux",
            "aarch64",
            ("linux", "arm64"),
            "package/vendor/aarch64-unknown-linux-musl/bin/codex",
        ),
        ("Darwin", "arm64", ("darwin", "arm64"), "package/vendor/aarch64-apple-darwin/bin/codex"),
        ("Darwin", "x86_64", ("darwin", "x64"), "package/vendor/x86_64-apple-darwin/bin/codex"),
        ("Windows", "AMD64", None, "package/vendor/x86_64-unknown-linux-musl/bin/codex"),
    ],
)
def test_host_target_and_codex_binary_relpath(
    monkeypatch, system, machine, expected_target, expected_codex
):
    monkeypatch.setattr(pins.platform, "system", lambda: system)
    monkeypatch.setattr(pins.platform, "machine", lambda: machine)
    assert pins.host_target() == expected_target
    assert pins.binary_relpath("codex") == expected_codex


@pytest.mark.parametrize(
    ("system", "machine", "harness", "expected_url_part"),
    [
        ("Linux", "aarch64", "claude_code", "@anthropic-ai/claude-code-linux-arm64"),
        ("Darwin", "arm64", "claude_code", "@anthropic-ai/claude-code-darwin-arm64"),
        ("Linux", "aarch64", "codex", "-linux-arm64"),
        ("Darwin", "arm64", "codex", "-darwin-arm64"),
        ("Linux", "aarch64", "opencode", "opencode-linux-arm64"),
        ("Darwin", "arm64", "opencode", "opencode-darwin-arm64"),
        ("Linux", "aarch64", "kimi", "kimi-code-linux-arm64.tar.gz"),
        ("Darwin", "arm64", "kimi", "kimi-code-darwin-arm64.tar.gz"),
        ("Linux", "aarch64", "grok", "linux-aarch64.gz"),
        ("Darwin", "arm64", "grok", "macos-aarch64.gz"),
        ("Linux", "aarch64", "antigravity", "linux-arm/cli_linux_arm64.tar.gz"),
        ("Darwin", "arm64", "antigravity", "darwin-arm/cli_mac_arm64.tar.gz"),
        ("Darwin", "x86_64", "antigravity", "darwin-x64/cli_mac_x64.tar.gz"),
    ],
)
def test_installer_selects_platform_specific_artifact(
    monkeypatch, tmp_path, system, machine, harness, expected_url_part
):
    import gzip
    import hashlib
    import io
    import tarfile

    monkeypatch.setattr(pins.platform, "system", lambda: system)
    monkeypatch.setattr(pins.platform, "machine", lambda: machine)
    monkeypatch.setattr(install.platform, "system", lambda: system)
    monkeypatch.setattr(install.platform, "machine", lambda: machine)

    seen_urls = []
    relpath = pins.binary_relpath(harness)

    antigravity_buf = io.BytesIO()
    with tarfile.open(fileobj=antigravity_buf, mode="w:gz") as tar:
        payload = b"agy-bin"
        info = tarfile.TarInfo("antigravity")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    antigravity_bytes = antigravity_buf.getvalue()
    antigravity_sha512 = hashlib.sha512(antigravity_bytes).hexdigest()
    target = pins.host_target()
    monkeypatch.setitem(
        install._ANTIGRAVITY_BUILDS,
        pins.harness_pins()["antigravity"],
        ("1.5.9-test", {target: antigravity_sha512}),
    )

    def fake_npm(package, version, work, destination):
        seen_urls.append(f"{package}/{version}")
        out = destination / relpath
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("#!/bin/sh\n")

    def fake_fetch_json(url):
        seen_urls.append(url)
        return {
            "platforms": {
                f"{target[0]}-{target[1]}": {"checksum": hashlib.sha256(b"kimi-bin").hexdigest()}
            }
        }

    def fake_fetch(url, destination, digest=None):
        seen_urls.append(url)
        if harness == "grok":
            data = gzip.compress(b"grok-bin")
        elif harness == "antigravity":
            data = antigravity_bytes
        else:
            data = b"kimi-bin"
        destination.write_bytes(data)
        if digest is not None:
            digest.update(data)

    def fake_extract(archive, destination):
        out = destination / relpath
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(archive.read_bytes())

    monkeypatch.setattr(install, "_npm", fake_npm)
    monkeypatch.setattr(install, "_fetch_json", fake_fetch_json)
    monkeypatch.setattr(install, "_fetch", fake_fetch)
    monkeypatch.setattr(install, "_extract", fake_extract)

    dest = tmp_path / "dest"
    dest.mkdir()
    install._INSTALLERS[harness](pins.harness_pins()[harness], tmp_path, dest, target)
    assert any(expected_url_part in url for url in seen_urls), seen_urls


@pytest.mark.parametrize(("system", "machine"), [("Linux", "aarch64"), ("Darwin", "arm64")])
def test_install_harnesses_includes_all_pinned_harnesses_on_arm64_and_darwin(
    monkeypatch, tmp_path, system, machine
):
    monkeypatch.setattr(pins.platform, "system", lambda: system)
    monkeypatch.setattr(pins.platform, "machine", lambda: machine)
    monkeypatch.setattr(install.platform, "system", lambda: system)
    monkeypatch.setattr(install.platform, "machine", lambda: machine)

    installed = []
    with monkeypatch.context() as m:
        m.setattr(
            install,
            "install_harness",
            lambda name, home=None, force=False, target=None: (
                installed.append(name) or (tmp_path / name)
            ),
        )
        result = install.install_harnesses(home=tmp_path)
    assert sorted(result) == HARNESSES
    assert sorted(installed) == HARNESSES


def test_install_harnesses_rejects_unsupported_host_platform(monkeypatch, tmp_path):
    monkeypatch.setattr(pins.platform, "system", lambda: "Windows")
    monkeypatch.setattr(pins.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(install.platform, "system", lambda: "Windows")
    monkeypatch.setattr(install.platform, "machine", lambda: "AMD64")

    with pytest.raises(RuntimeError, match="does not support Windows AMD64"):
        install.install_harnesses(home=tmp_path)


def test_install_keeps_host_and_guest_versions_separate(monkeypatch, tmp_path):
    monkeypatch.setattr(install, "host_target", lambda: ("darwin", "arm64"))
    monkeypatch.setattr(pins, "host_target", lambda: ("darwin", "arm64"))
    monkeypatch.setitem(install._INSTALLERS, "grok", _fake_installer("grok {version}"))
    guest_target = ("linux", "arm64")
    host = install.install_harness("grok", tmp_path)
    guest = install.install_harness("grok", tmp_path, target=guest_target)
    assert host != guest
    assert pins.managed_binary("grok", tmp_path) == host
    assert pins.managed_binary("grok", tmp_path, target=guest_target) == guest
