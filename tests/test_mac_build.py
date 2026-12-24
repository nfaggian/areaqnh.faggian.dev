"""The C build on a Mac whose default SDK the linker can't read, with a stand-in for ``cc``.

The stand-in fails as Apple's linker does unless ``SDKROOT`` names an SDK
it knows, and otherwise writes the output file. No Mac is needed.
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
def mac(monkeypatch, tmp_path):
    """``hatch_build`` on a made-up Mac: SDKs 27.2 (the default), 27.0, 26.5, 26.2 and 15.4."""
    parts = "hatchling.builders.hooks.plugin.interface".split(".")
    for i in range(1, len(parts) + 1):
        name = ".".join(parts[:i])
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules[".".join(parts)].BuildHookInterface = object
    spec = importlib.util.spec_from_file_location("_hatch_build_mac", ROOT / "hatch_build.py")
    hb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hb)

    sdks = tmp_path / "SDKs"
    for version in ("27.2", "27.0", "26.5", "26.2", "15.4"):
        (sdks / f"MacOSX{version}.sdk").mkdir(parents=True)
    for link, to in (("MacOSX", "27.2"), ("MacOSX27", "27.2"), ("MacOSX26", "26.5")):
        (sdks / f"{link}.sdk").symlink_to(f"MacOSX{to}.sdk")
    package = tmp_path / "src" / "areaqnh"
    package.mkdir(parents=True)
    for name in ("_native.c", "_fast.c"):
        (package / name).write_text("int x = 0;\n")
    tried = tmp_path / "tried"
    cc = tmp_path / "cc"
    cc.write_text(f"""#!{sys.executable}
import os, sys
from pathlib import Path
if "-fopenmp" in sys.argv:
    sys.exit("clang: error: unsupported option '-fopenmp'")
sdk = Path(os.environ.get("SDKROOT") or {str(sdks / "MacOSX.sdk")!r}).resolve()
with open({str(tried)!r}, "a") as f:
    f.write(sdk.name + "\\n")
if sdk.name not in os.environ["GOOD_SDKS"].split():
    sys.exit(os.environ["CC_SAYS"].format(sdk=sdk))
Path(sys.argv[sys.argv.index("-o") + 1]).write_bytes(b"built")
""")
    cc.chmod(0o755)
    monkeypatch.setattr(hb, "MAC_SDK_DIRS", (sdks, tmp_path / "no Xcode"))
    monkeypatch.setattr(hb.sys, "platform", "darwin")
    monkeypatch.setattr(hb, "sysconfig", types.SimpleNamespace(
        get_config_var=lambda _name: ".cpython-313-darwin.so", get_paths=lambda: {"include": str(tmp_path)},
    ))
    (tmp_path / "Python.h").touch()
    monkeypatch.setenv("CC", str(cc))
    monkeypatch.setenv("GOOD_SDKS", "MacOSX26.5.sdk MacOSX26.2.sdk MacOSX15.4.sdk")
    monkeypatch.setenv("CC_SAYS", TAPI)
    monkeypatch.delenv("SDKROOT", raising=False)
    monkeypatch.delenv("AREAQNH_NATIVE", raising=False)

    def build():
        tried.write_text("")
        hb._works.clear()
        built = hb.compile_kernels(tmp_path), hb.compile_fast(tmp_path)
        assert not list(package.glob("*.tmp"))
        return [b is not None and b.read_bytes() == b"built" for b in built], tried.read_text().split()

    return types.SimpleNamespace(build=build, sdks=sdks)


def test_newest_older_sdk_that_links_is_used(mac, capsys):
    built, tried = mac.build()
    assert built == [True, True]
    # The second library goes straight to the SDK that worked for the first.
    assert tried == ["MacOSX27.2.sdk", "MacOSX27.0.sdk", "MacOSX26.5.sdk", "MacOSX26.5.sdk"]
    said = capsys.readouterr().err.splitlines()
    assert said == ["areaqnh: the default macOS SDK didn't work, so the C code is built with MacOSX26.5.sdk"]
    assert "SDKROOT" not in os.environ


def test_sdkroot_set_to_the_default_by_apples_make_still_retries(mac, monkeypatch):
    for default in (mac.sdks / "MacOSX.sdk", mac.sdks / "MacOSX27.2.sdk"):
        monkeypatch.setenv("SDKROOT", str(default))
        built, tried = mac.build()
        assert built == [True, True] and "MacOSX26.5.sdk" in tried


def test_a_chosen_sdkroot_is_left_alone(mac, monkeypatch, capsys):
    monkeypatch.setenv("SDKROOT", str(mac.sdks / "MacOSX15.4.sdk"))
    assert mac.build() == ([True, True], ["MacOSX15.4.sdk"] * 2)
    assert capsys.readouterr().err == ""

    monkeypatch.setenv("SDKROOT", str(mac.sdks / "MacOSX27.0.sdk"))
    assert mac.build() == ([False, False], ["MacOSX27.0.sdk"] * 2)
    assert "SDKROOT names" in capsys.readouterr().err


def test_no_sdk_works_gives_a_short_message(mac, monkeypatch, capsys):
    monkeypatch.setenv("GOOD_SDKS", "")
    built, tried = mac.build()
    assert built == [False, False]
    assert tried[:5] == [f"MacOSX{v}.sdk" for v in ("27.2", "27.0", "26.5", "26.2", "15.4")]
    said = capsys.readouterr().err
    assert "Apple's linker can't read the installed macOS SDK" in said and "SDKROOT" in said
    assert "tapi" not in said and "arm64e" not in said
    assert len(said.splitlines()) == 6  # three for each library


def test_another_error_is_shown_as_it_is(mac, monkeypatch, capsys):
    monkeypatch.setenv("GOOD_SDKS", "")
    monkeypatch.setenv("CC_SAYS", "_native.c:1:1: error: expected ';'")
    assert mac.build()[0] == [False, False]
    said = capsys.readouterr().err
    assert "expected ';'" in said and "Apple's linker" not in said


def test_a_default_that_links_is_used_quietly(mac, monkeypatch, capsys):
    monkeypatch.setenv("GOOD_SDKS", "MacOSX27.2.sdk")
    assert mac.build() == ([True, True], ["MacOSX27.2.sdk"] * 2)
    assert capsys.readouterr().err == ""


def test_other_systems_never_retry(mac, monkeypatch, capsys):
    monkeypatch.setattr(sys, "platform", "linux")
    assert mac.build() == ([False, False], ["MacOSX27.2.sdk"] * 2)
    said = capsys.readouterr().err
    assert "tapi error" in said and "Apple's linker" not in said
