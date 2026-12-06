"""Executable repository architecture & hygiene invariants.

Replaces unstructured prose rules previously scattered across CONTRIBUTING.md,
COHESION_PLAN.md, audit docs, and plan specs with fast (<1 s), pure-AST/import
checks enforced in CI.
"""
from __future__ import annotations

import ast
import glob
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "smile_msi"

GUI_LIBS = {"PySide6", "PyQt5", "PyQt6", "pyqtgraph"}
OPTIONAL_HEAVY_DEPS = {
    "torch",
    "shap",
    "anndata",
    "SimpleITK",
    "skimage",
    "cellpose",
    "stardist",
    "metaspace",
    "colorcet",
    "mcp",
    "qtawesome",
    "OpenGL",
}


def _iter_py(base: Path, *, recursive: bool = True) -> list[Path]:
    pattern = "**/*.py" if recursive else "*.py"
    return sorted(base.glob(pattern))


def _top_level_imports(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name.split(".")[0]))
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.append((node.lineno, node.module.split(".")[0]))
    return found


def test_engine_never_imports_gui_at_top_level():
    """Core engine modules (smile_msi/*.py) must stay GUI-agnostic."""
    leaks = []
    for path in _iter_py(PKG, recursive=False):
        for lineno, mod in _top_level_imports(path):
            if mod in GUI_LIBS:
                leaks.append(f"{path.relative_to(ROOT)}:{lineno} imports {mod}")
    assert not leaks, "Engine modules must not import GUI libraries:\n" + "\n".join(leaks)


def test_optional_heavy_deps_are_lazy_imported():
    """Optional extras must be lazy-imported so `pip install -e .` always imports cleanly."""
    leaks = []
    for path in _iter_py(PKG, recursive=True):
        for lineno, mod in _top_level_imports(path):
            if mod in OPTIONAL_HEAVY_DEPS:
                leaks.append(f"{path.relative_to(ROOT)}:{lineno} top-level imports {mod}")
    assert not leaks, "Optional heavy deps must be lazy-imported:\n" + "\n".join(leaks)


def test_gui_icon_names_exist_in_spec():
    """All canonical icon lookups in smile_msi/gui/ must reference smile_msi.gui.icons.SPEC."""
    # Parse icons.SPEC keys statically so this test stays Qt-free and fast.
    icons_path = PKG / "gui" / "icons.py"
    tree = ast.parse(icons_path.read_text(encoding="utf-8"), filename=str(icons_path))
    spec_keys: set[str] = set()
    for node in tree.body:
        target_name = None
        value = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name, value = node.target.id, node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name, value = node.targets[0].id, node.value
        if target_name == "SPEC" and isinstance(value, ast.Dict):
            for k in value.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    spec_keys.add(k.value)
    assert spec_keys, "Failed to parse icons.SPEC keys"

    bad = []
    for path in _iter_py(PKG / "gui", recursive=True):
        ptree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(ptree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            key_arg = None
            if name in ("icon", "icon_button") and node.args:
                key_arg = node.args[0]
            elif name == "tool_button":
                for kw in node.keywords:
                    if kw.arg == "name":
                        key_arg = kw.value
                        break
            if isinstance(key_arg, ast.Constant) and isinstance(key_arg.value, str):
                if key_arg.value not in spec_keys:
                    bad.append(f"{path.relative_to(ROOT)}:{node.lineno} {name}({key_arg.value!r})")
    assert not bad, "Unknown icon keys (add to smile_msi/gui/icons.py SPEC):\n" + "\n".join(bad)


def test_no_hardcoded_personal_home_paths():
    """Package source must not contain hardcoded developer home paths."""
    pat = re.compile(r"(/Users/[a-zA-Z0-9._-]+/|C:\\\\Users\\\\)")
    leaks = []
    for path in _iter_py(PKG, recursive=True):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pat.search(line):
                leaks.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()[:80]}")
    assert not leaks, "Hardcoded personal home paths found:\n" + "\n".join(leaks)


def test_single_source_of_default_tol_ppm():
    """DEFAULT_TOL_PPM must be defined only in smile_msi/constants.py."""
    dupes = []
    for path in _iter_py(PKG, recursive=True):
        if path.name == "constants.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id == "DEFAULT_TOL_PPM":
                        dupes.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not dupes, "Duplicate DEFAULT_TOL_PPM definitions (import from smile_msi.constants):\n" + "\n".join(dupes)


def test_registry_entries_are_valid():
    """Every StepDef in smile_msi.registry.REGISTRY must have complete metadata and dispatch."""
    from smile_msi import registry

    assert registry.REGISTRY, "REGISTRY is empty"
    for step_id, sd in registry.REGISTRY.items():
        assert sd.id == step_id, f"Mismatched step id: {sd.id!r} != {step_id!r}"
        assert sd.name and sd.name.strip(), f"Step {step_id!r} missing name"
        assert sd.category and sd.category.strip(), f"Step {step_id!r} missing category"
        assert sd.description and sd.description.strip(), f"Step {step_id!r} missing description"
        assert callable(sd.run) or (sd.view and sd.view.strip()), f"Step {step_id!r} has neither run nor view"


def test_launch_script_calls_freeze_support():
    """PyInstaller entry point must call multiprocessing.freeze_support()."""
    text = (ROOT / "scripts" / "launch.py").read_text(encoding="utf-8")
    assert "freeze_support()" in text


def test_agent_fix_workflow_references_existing_doc():
    """Every root markdown doc referenced by agent-fix.yml must exist in the repo."""
    wf = ROOT / ".github" / "workflows" / "agent-fix.yml"
    if not wf.exists():
        return
    text = wf.read_text(encoding="utf-8")
    for doc in sorted(set(re.findall(r"\b([A-Z][A-Z0-9_]*\.md)\b", text))):
        assert (ROOT / doc).exists(), f"agent-fix.yml references {doc}, which does not exist"


def test_version_is_valid_semver():
    """smile_msi.__version__ must be a valid semantic version string."""
    import smile_msi

    assert re.fullmatch(r"\d+\.\d+\.\d+([a-zA-Z0-9.-]*)", smile_msi.__version__)


def test_script_api_namespace_funcs_exist():
    """Every function listed in ScriptAPI.NAMESPACE_FUNCS must be a callable method on ScriptAPI."""
    from smile_msi.scripting import ScriptAPI

    missing = [
        name for name in ScriptAPI.NAMESPACE_FUNCS
        if not callable(getattr(ScriptAPI, name, None))
    ]
    assert not missing, f"ScriptAPI.NAMESPACE_FUNCS references missing callables: {missing}"
