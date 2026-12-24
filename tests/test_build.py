"""``hatch_build.py``: when the C code is compiled, and what happens when it can't be.

A stand-in for ``cc`` writes the output file, so no compiler is needed. The
Mac tests make up a Mac whose default SDK the linker can't read: there the
stand-in fails as Apple's linker does unless ``SDKROOT`` names an SDK it knows.
"""

import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TAPI = """ld: multiple errors: tapi error: malformed file
{sdk}/usr/lib/libSystem.B.tbd:4:20: error: unknown architecture
                   arm64e.x1-macos, arm64e.x1-maccatalyst ]
clang: error: linker command failed with exit code 1 (use -v to see invocation)
"""


@pytest.fixture
def build(monkeypatch, tmp_path):
    """``hatch_build`` for a package of one C file in ``tmp_path``, with ``cc`` the stand-in."""
    parts = "hatchling.builders.hooks.plugin.interface".split(".")
    for i in range(1, len(parts) + 1):
        name = ".".join(parts[:i])
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules[".".join(parts)].BuildHookInterface = object
    spec = importlib.util.spec_from_file_location("_hatch_build", ROOT / "hatch_build.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)

    package = tmp_path / "src" / "areaqnh"
    package.mkdir(parents=True)
    (package / "_kernels.c").write_text("int x = 0;\n")
    (tmp_path / "Python.h").touch()
    monkeypatch.setattr(build, "sysconfig", types.SimpleNamespace(
        get_config_var=lambda _name: ".cpython-313-test.so", get_paths=lambda: {"include": str(tmp_path)},
    ))
    cc = tmp_path / "cc"
    cc.write_text(f"""#!{sys.executable}
import sys
from pathlib import Path
Path(sys.argv[sys.argv.index("-o") + 1]).write_bytes(b"built")
""")
    cc.chmod(0o755)
    monkeypatch.setenv("CC", str(cc))
    monkeypatch.delenv("SDKROOT", raising=False)
    monkeypatch.delenv("AREAQNH_NATIVE", raising=False)
    return build


@pytest.fixture
def mac(build, monkeypatch, tmp_path):
    """A Mac with SDKs 27.2 (the default), 27.0, 26.5, 26.2 and 15.4. ``build()`` gives (worked, SDKs tried)."""
    sdks = tmp_path / "SDKs"
    for version in ("27.2", "27.0", "26.5", "26.2", "15.4"):
        (sdks / f"MacOSX{version}.sdk").mkdir(parents=True)
    for link, to in (("MacOSX", "27.2"), ("MacOSX27", "27.2"), ("MacOSX26", "26.5")):
        (sdks / f"{link}.sdk").symlink_to(f"MacOSX{to}.sdk")
    tried = tmp_path / "tried"
    (tmp_path / "cc").write_text(f"""#!{sys.executable}
import os, sys
from pathlib import Path
sdk = Path(os.environ.get("SDKROOT") or {str(sdks / "MacOSX.sdk")!r}).resolve()
with open({str(tried)!r}, "a") as f:
    f.write(sdk.name + "\\n")
if sdk.name not in os.environ["GOOD_SDKS"].split():
    sys.exit(os.environ["CC_SAYS"].format(sdk=sdk))
Path(sys.argv[sys.argv.index("-o") + 1]).write_bytes(b"built")
""")
    monkeypatch.setattr(build, "MAC_SDK_DIRS", (sdks, tmp_path / "no Xcode"))
    monkeypatch.setattr(build.sys, "platform", "darwin")
    monkeypatch.setenv("GOOD_SDKS", "MacOSX26.5.sdk MacOSX26.2.sdk MacOSX15.4.sdk")
    monkeypatch.setenv("CC_SAYS", TAPI)

    def run():
        tried.write_text("")
        built = build.compile_kernels(tmp_path)
        assert not list(tmp_path.glob("src/areaqnh/*.tmp"))
        return built is not None and built.read_bytes() == b"built", tried.read_text().split()

    return types.SimpleNamespace(build=run, sdks=sdks)


def _built(tmp_path):
    return sorted(p.name for p in tmp_path.glob("src/areaqnh/_kernels*.so"))


def test_a_build_replaces_the_libraries_of_earlier_ones(build, tmp_path):
    package = tmp_path / "src" / "areaqnh"
    for old in ("_kernels.so", "_kernels.cpython-311-test.so"):
        (package / old).write_bytes(b"old")
    assert build.compile_kernels(tmp_path) == package / "_kernels.cpython-313-test.so"
    assert _built(tmp_path) == ["_kernels.cpython-313-test.so"]


@pytest.mark.parametrize("why", ["not wanted", "Windows", "no compiler", "no Python.h", "compiler fails"])
def test_without_the_c_code_nothing_is_left_behind(build, monkeypatch, tmp_path, why):
    (tmp_path / "src" / "areaqnh" / "_kernels.so").write_bytes(b"old")
    if why == "not wanted":
        monkeypatch.setenv("AREAQNH_NATIVE", "0")
    elif why == "Windows":
        monkeypatch.setattr(build.sys, "platform", "win32")
    elif why == "no compiler":
        monkeypatch.delenv("CC")
        monkeypatch.setattr(build.shutil, "which", lambda _name: None)
    elif why == "no Python.h":
        (tmp_path / "Python.h").unlink()
    else:
        monkeypatch.setenv("CC", "false")
    assert build.compile_kernels(tmp_path) is None
    assert _built(tmp_path) == []


def test_only_wheels_get_the_library(build, tmp_path):
    hook = build.CustomBuildHook()
    hook.root, hook.target_name = str(tmp_path), "sdist"
    data = {"artifacts": []}
    hook.initialize("standard", data)
    assert data == {"artifacts": []}

    hook.target_name = "wheel"
    hook.initialize("standard", data)
    assert data == {"artifacts": ["src/areaqnh/_kernels.cpython-313-test.so"], "pure_python": False, "infer_tag": True}


def test_newest_older_sdk_that_links_is_used(mac, capsys):
    assert mac.build() == (True, ["MacOSX27.2.sdk", "MacOSX27.0.sdk", "MacOSX26.5.sdk"])
    said = capsys.readouterr().err.splitlines()
    assert said == ["areaqnh: the default macOS SDK didn't work, so the C code is built with MacOSX26.5.sdk"]
    assert "SDKROOT" not in os.environ


def test_sdkroot_set_to_the_default_by_apples_make_still_retries(mac, monkeypatch):
    for default in (mac.sdks / "MacOSX.sdk", mac.sdks / "MacOSX27.2.sdk"):
        monkeypatch.setenv("SDKROOT", str(default))
        built, tried = mac.build()
        assert built and "MacOSX26.5.sdk" in tried


def test_a_chosen_sdkroot_is_left_alone(mac, monkeypatch, capsys):
    monkeypatch.setenv("SDKROOT", str(mac.sdks / "MacOSX15.4.sdk"))
    assert mac.build() == (True, ["MacOSX15.4.sdk"])
    assert capsys.readouterr().err == ""

    monkeypatch.setenv("SDKROOT", str(mac.sdks / "MacOSX27.0.sdk"))
    assert mac.build() == (False, ["MacOSX27.0.sdk"])
    assert "SDKROOT names" in capsys.readouterr().err


def test_no_sdk_works_gives_a_short_message(mac, monkeypatch, capsys):
    monkeypatch.setenv("GOOD_SDKS", "")
    assert mac.build() == (False, [f"MacOSX{v}.sdk" for v in ("27.2", "27.0", "26.5", "26.2", "15.4")])
    said = capsys.readouterr().err
    assert "Apple's linker can't read the installed macOS SDK" in said and "SDKROOT" in said
    assert "tapi" not in said and "arm64e" not in said
    assert len(said.splitlines()) == 3


def test_another_error_is_shown_as_it_is(mac, monkeypatch, capsys):
    monkeypatch.setenv("GOOD_SDKS", "")
    monkeypatch.setenv("CC_SAYS", "_kernels.c:1:1: error: expected ';'")
    assert not mac.build()[0]
    said = capsys.readouterr().err
    assert "expected ';'" in said and "Apple's linker" not in said


def test_a_default_that_links_is_used_quietly(mac, monkeypatch, capsys):
    monkeypatch.setenv("GOOD_SDKS", "MacOSX27.2.sdk")
    assert mac.build() == (True, ["MacOSX27.2.sdk"])
    assert capsys.readouterr().err == ""


def test_other_systems_never_retry(mac, monkeypatch, capsys):
    monkeypatch.setattr(sys, "platform", "linux")
    assert mac.build() == (False, ["MacOSX27.2.sdk"])
    said = capsys.readouterr().err
    assert "tapi error" in said and "Apple's linker" not in said
