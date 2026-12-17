"""Dependency-closure provenance for reproducible Phase 5 experiments.

Phase 4 recorded its sources by globbing a package directory and
comparing the whole listing, so adding any unrelated module to the
package invalidated an untouched record. This module records the
**transitive import closure actually reached from a run's entry points**
instead. Adding a file nobody imports changes nothing; editing a file the
run really depends on is detected.

The closure is computed statically with :mod:`ast`. Nothing is imported,
so recording a manifest has no side effects and cannot execute project
code. Only project-internal modules are followed; the standard library is
pinned by the recorded interpreter version instead.
"""

import ast
import hashlib
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path

SCHEMA = "provenance/1"
ROOTS: tuple[Path, ...] = (Path("src"), Path("."))
# Top-level names that belong to this project. Everything else is treated
# as standard library or third party and pinned by version, not digest.
PROJECT_PACKAGES = ("ev_charging", "experiments", "tests")


def phase5_seeds(master: int, run: int) -> dict[str, int]:
    """Derive role-specific streams separately from allocated scenario IDs.

    The caller records the master and a unique run index. Keep the top
    bit clear for signed 64-bit APIs and tag even the low bits by role.
    """
    if any(type(n) is not int or n < 0 for n in (master, run)):
        raise ValueError("Expected nonnegative integer master and run IDs")
    roles = ("initialization", "exploration", "ties", "replay", "evaluation")
    seeds = {}
    for tag, role in enumerate(roles, start=1):
        key = f"ev-phase5-v1:{master}:{run}:{role}".encode("ascii")
        bits = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
        seeds[role] = (1 << 62) | ((bits >> 5) << 3) | tag
    return seeds


def digest(path: Path) -> str:
    """SHA-256 of one file, read as bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _module_path(name: str, roots: tuple[Path, ...]) -> Path | None:
    """Locate a project module or package without importing it."""
    parts = name.split(".")
    if not parts or parts[0] not in PROJECT_PACKAGES:
        return None
    for root in roots:
        direct = root.joinpath(*parts).with_suffix(".py")
        if direct.is_file():
            return direct
        package = root.joinpath(*parts, "__init__.py")
        if package.is_file():
            return package
    return None


def _imports(path: Path, name: str) -> set[str]:
    """Collect absolute and relative imports from one source file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    package = name.rsplit(".", 1)[0] if path.name != "__init__.py" else name
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                trimmed = base[:len(base) - node.level + 1]
                prefix = ".".join([*trimmed, node.module] if node.module
                                  else trimmed)
            else:
                prefix = node.module or ""
            if prefix:
                found.add(prefix)
                found.update(f"{prefix}.{a.name}" for a in node.names)
    return found


def closure(
    entries: tuple[str, ...], roots: tuple[Path, ...] = ROOTS,
) -> dict[str, Path]:
    """Return every project module reachable from the entry points.

    The entry points themselves are included. Resolution is static, so a
    module imported only inside a function still counts as a dependency.
    """
    if not entries:
        raise ValueError("Expected at least one entry module")
    found: dict[str, Path] = {}
    pending = list(entries)
    while pending:
        name = pending.pop()
        if name in found:
            continue
        path = _module_path(name, roots)
        if path is None:
            if name in entries:
                raise ValueError(f"Unknown entry module {name}")
            continue  # A submodule name that is really an imported object.
        found[name] = path
        # Importing a submodule executes each regular package initializer.
        parts = name.split(".")
        pending.extend(".".join(parts[:i]) for i in range(1, len(parts)))
        pending.extend(_imports(path, name))
    return dict(sorted(found.items()))


def git_revision() -> dict[str, str | bool | None]:
    """Record the commit a replay should check out, and whether it is clean."""
    def run(*args: str) -> str | None:
        try:
            out = subprocess.run(("git", *args), capture_output=True,
                                 text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    revision = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {
        "revision": revision,
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None if status is None else bool(status),
    }


@dataclass(frozen=True, slots=True)
class Provenance:
    """One experiment's recorded dependencies and environment."""

    schema: str
    entries: tuple[str, ...]
    modules: dict[str, str]
    configs: dict[str, str]
    inputs: dict[str, str]
    python: str
    implementation: str
    platform_system: str
    platform_machine: str
    packages: dict[str, str] = field(default_factory=dict)
    git: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Plain JSON-serializable mapping, with sorted dependency keys."""
        return asdict(self) | {"entries": list(self.entries)}


@dataclass(frozen=True, slots=True)
class Drift:
    """What changed between a recorded manifest and the current tree."""

    changed: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    added: tuple[str, ...] = ()
    environment: tuple[str, ...] = ()
    informational: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """True when nothing the experiment depended on has moved."""
        return not (self.changed or self.missing or self.added
                    or self.environment)

    def describe(self) -> str:
        """One readable line per category, for logs and failure messages."""
        parts = ["No dependency drift"] if self.ok else []
        for label, items in (("changed", self.changed),
                             ("missing", self.missing),
                             ("newly required", self.added),
                             ("environment", self.environment),
                             ("informational", self.informational)):
            if items:
                parts.append(f"{label}: {', '.join(items)}")
        return "; ".join(parts)


def record(
    entries: tuple[str, ...],
    configs: tuple[Path | str, ...] = (),
    inputs: tuple[Path | str, ...] = (),
    packages: dict[str, str] | None = None,
    roots: tuple[Path, ...] = ROOTS,
) -> Provenance:
    """Capture the dependency closure, declared files and environment."""
    modules = closure(tuple(entries), roots)
    return Provenance(
        schema=SCHEMA,
        entries=tuple(entries),
        modules={name: digest(path) for name, path in modules.items()},
        configs={str(p): digest(Path(p)) for p in sorted(map(str, configs))},
        inputs={str(p): digest(Path(p)) for p in sorted(map(str, inputs))},
        python=platform.python_version(),
        implementation=platform.python_implementation(),
        platform_system=platform.system(),
        platform_machine=platform.machine(),
        packages=dict(sorted((packages or {}).items())),
        git=git_revision(),
    )


def _environment_drift(recorded: dict) -> list[str]:
    """Reject interpreter, platform and declared distribution mismatches."""
    current = {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform_system": platform.system(),
        "platform_machine": platform.machine(),
    }
    errors = [f"{k}: {recorded.get(k)!r} -> {v!r}"
              for k, v in current.items() if recorded.get(k) != v]
    packages = recorded.get("packages")
    if not isinstance(packages, dict):
        raise ValueError("Expected a package version mapping")
    for name, expected in packages.items():
        if not (isinstance(name, str) and name and isinstance(expected, str)
                and expected):
            raise ValueError("Expected a distribution name and exact version")
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            errors.append(f"missing package {name} (expected {expected})")
        else:
            if installed != expected:
                errors.append(f"{name}: {expected} -> {installed}")
    return errors


def compare(recorded: dict, roots: tuple[Path, ...] = ROOTS) -> Drift:
    """Detect drift in real dependencies and ignore unrelated additions.

    ``added`` lists modules the entry points import **now** that were not
    recorded, which means the dependency set itself grew. A file added to
    the package but imported by nothing never appears anywhere here.
    """
    if recorded.get("schema") != SCHEMA:
        raise ValueError(f"Unsupported provenance schema {recorded.get('schema')}")
    entries = tuple(recorded["entries"])
    current = closure(entries, roots)
    stored: dict[str, str] = recorded["modules"]
    changed, missing = [], []
    for name, expected in sorted(stored.items()):
        path = current.get(name) or _module_path(name, roots)
        if path is None or not path.is_file():
            missing.append(name)
        elif digest(path) != expected:
            changed.append(name)
    for label, declared in (("config", recorded.get("configs", {})),
                            ("input", recorded.get("inputs", {}))):
        for key, expected in sorted(declared.items()):
            path = Path(key)
            if not path.is_file():
                missing.append(f"{label}:{key}")
            elif digest(path) != expected:
                changed.append(f"{label}:{key}")
    previous = recorded.get("git", {})
    notes = tuple(
        f"git.{key}: {previous.get(key)!r} -> {value!r}"
        for key, value in git_revision().items() if previous.get(key) != value
    )
    return Drift(
        changed=tuple(changed),
        missing=tuple(missing),
        added=tuple(sorted(set(current) - set(stored))),
        environment=tuple(_environment_drift(recorded)),
        informational=notes,
    )


def verify(recorded: dict, roots: tuple[Path, ...] = ROOTS) -> None:
    """Raise unless every recorded dependency is present and unchanged."""
    drift = compare(recorded, roots)
    if not drift.ok:
        raise ValueError(f"Dependency drift: {drift.describe()}")
