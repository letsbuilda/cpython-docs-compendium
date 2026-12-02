#!/usr/bin/env python3
"""Enumerate the standard library's public API surface by introspection.

Emits one JSON record per documentable entity (JSONL) for THIS interpreter, build,
and platform only -- what exists here, which differs across OS and Python version.

Stdlib only, no third-party deps. Run:
    python stdlib_introspect.py [-o out.jsonl] [--include-dunders] [--include-private]
                                [--md-summary PATH] [--min-entities N]

When --md-summary PATH is given (or the env var GITHUB_STEP_SUMMARY is set), the
stats are also rendered as Markdown there. --min-entities is a sanity gate: a build
that produces fewer records than that exits non-zero, because a near-empty dump means
something broke rather than a real result.

Per-type dunders are excluded by default (the docs cover them in the data model
section); --include-dunders keeps them, flagged with is_dunder=True.
"""

import argparse
import contextlib
import importlib
import inspect
import io
import json
import os
import pkgutil
import platform
import sys
import warnings
from collections import Counter
from collections.abc import Generator, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any, TypeAlias

Record: TypeAlias = dict[str, Any]

# Modules with import-time side effects (browser/print) or that we never document.
SKIP_MODULES = {
    "antigravity",  # opens a web browser on import
    "this",  # prints the Zen of Python
    "__hello__",
    "__phello__",  # print on import
    "__main__",  # importing it returns the running introspection script itself
    "test",  # CPython's own test suite
    "idlelib",  # the IDLE GUI app
    "turtledemo",  # demo scripts
    "lib2to3",  # grammar/test heavy; removed in 3.13
}
TEST_PARTS = {"test", "tests"}
TOP_MODULES = 12
FAILED_PREVIEW = 18
DOC_FIRSTLINE_LIMIT = 100


def is_dunder(name: str) -> bool:
    """Return whether ``name`` is a ``__dunder__`` (leading/trailing ``__`` around a non-empty body)."""
    return len(name) > len("____") and name.startswith("__") and name.endswith("__")


def is_private(name: str) -> bool:
    """Return whether ``name`` is private (``_``-prefixed and not a dunder)."""
    return name.startswith("_") and not is_dunder(name)


@contextlib.contextmanager
def _silenced() -> Generator[None, None, None]:
    """Swallow stdout/stderr/warnings during risky imports."""
    sink = io.StringIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            yield


def safe_import(name: str) -> ModuleType | None:
    """Import ``name``, returning the module or ``None`` if it cannot be imported here."""
    short_name = name.rpartition(".")[-1]
    if name in SKIP_MODULES or short_name in SKIP_MODULES:
        return None
    print(f"  importing {name}", flush=True)
    try:
        with _silenced():
            return importlib.import_module(name)
    except KeyboardInterrupt:
        raise
    except BaseException:  # ImportError, platform gates, missing C libs, etc.
        return None


def roster(include_private: bool) -> Iterator[tuple[str, ModuleType | None]]:
    """Yield (name, imported-module-or-None) for every stdlib module to document."""
    seen: set[str] = set()
    # is_private, not startswith("_"), so documented dunder modules (__future__) stay in.
    names = sorted(name for name in sys.stdlib_module_names if include_private or not is_private(name))
    for top_level in names:
        yield from _emit(top_level, include_private, seen)


def _emit(name: str, include_private: bool, seen: set[str]) -> Iterator[tuple[str, ModuleType | None]]:
    if name in seen:
        return
    seen.add(name)
    short_name = name.rpartition(".")[-1]
    if name in SKIP_MODULES or short_name in SKIP_MODULES or short_name in TEST_PARTS:
        return
    module = safe_import(name)
    yield name, module
    if module is not None and hasattr(module, "__path__"):
        try:
            with _silenced():
                submodules = [info.name for info in pkgutil.iter_modules(module.__path__, name + ".")]
        except Exception:
            submodules = []
        for submodule in sorted(submodules):
            submodule_short = submodule.rpartition(".")[-1]
            # __main__ submodules are `python -m pkg` entry points, not API surface, and
            # importing them RUNS code (tkinter opens a Tk mainloop, asyncio starts a stdin
            # REPL). Never import them -- nor any other dunder-named submodule.
            if (
                is_dunder(submodule_short)
                or (is_private(submodule_short) and not include_private)
                or submodule_short in TEST_PARTS
            ):
                continue
            yield from _emit(submodule, include_private, seen)


SEEN: dict[int, str] = {}  # id(obj) -> canonical qualname (first sighting)
RECORDS: dict[str, Record] = {}
PendingName: TypeAlias = tuple[str, str, str, str, bool]  # (qualname, module, parent, short_name, in_class)
# id(obj) -> (entity, [names seen before any canonical record]). Attached as aliases once a
# canonical record exists; entities whose defining module is never walked (private C modules
# like _functools) are promoted to canonical records by flush_pending() after the walk.
PENDING: dict[int, tuple[Any, list[PendingName]]] = {}


def kind_of(entity: object, in_class: bool) -> str:
    """Classify an entity as module/class/exception/property/descriptor/method/function/data."""
    if inspect.ismodule(entity):
        return "module"
    if isinstance(entity, type):
        return "exception" if issubclass(entity, BaseException) else "class"
    if isinstance(entity, property):
        return "property"
    if inspect.isgetsetdescriptor(entity) or inspect.ismemberdescriptor(entity):
        return "descriptor"
    if inspect.isroutine(entity):  # function / builtin / method / method_descriptor
        return "method" if in_class else "function"
    return "data"


def get_signature(entity: object) -> tuple[str | None, str]:
    """Return (signature_text, source) where source is ``inspect``/``text_signature``/``none``."""
    if callable(entity):
        # Exception, not just ValueError/TypeError: signature() evaluates __text_signature__
        # defaults, which can raise anything (select.epoll.register -> AttributeError).
        with contextlib.suppress(Exception):
            return str(inspect.signature(entity)), "inspect"
    text_signature = getattr(entity, "__text_signature__", None)
    return (text_signature, "text_signature") if text_signature else (None, "none")


def doc_info(entity: object) -> tuple[bool, bool, str]:
    """Return (has_own_doc, has_resolved_doc, first_line) for an entity."""
    entity_doc = getattr(entity, "__doc__", None)
    if (
        entity_doc is not None
        and not isinstance(entity, type)
        and not inspect.ismodule(entity)
        and entity_doc == getattr(type(entity), "__doc__", None)
    ):
        # Plain values (math.pi, errno.E2BIG) reach their type's docstring through attribute
        # lookup; that documents the type, not the entity.
        return False, False, ""
    has_own_doc = bool(entity_doc)
    resolved_doc = inspect.getdoc(entity)
    first_line = ""
    if resolved_doc and resolved_doc.strip():
        first_line = resolved_doc.strip().splitlines()[0][:DOC_FIRSTLINE_LIMIT]
    return has_own_doc, bool(resolved_doc), first_line


def attach(canonical: str, alias: str) -> None:
    """Record ``alias`` as another name for the entity canonically known as ``canonical``."""
    existing = RECORDS.get(canonical)
    if existing is not None and alias != canonical and alias not in existing["aliases"]:
        existing["aliases"].append(alias)


def note_alias(entity: object, qualname: str, module: str, parent: str, short_name: str, in_class: bool) -> None:
    """Remember a non-canonical name: attached as an alias now or later, or promoted at flush time."""
    object_id = id(entity)
    if object_id in SEEN:
        attach(SEEN[object_id], qualname)
    else:
        PENDING.setdefault(object_id, (entity, []))[1].append((qualname, module, parent, short_name, in_class))


def record(qualname: str, kind: str, module: str, parent: str | None, entity: object, short_name: str) -> None:
    """Build and store the JSON record for one entity."""
    signature, signature_source = (
        get_signature(entity) if kind in {"function", "method", "class", "exception"} else (None, "n/a")
    )
    has_own_doc, has_resolved_doc, first_line = doc_info(entity)
    RECORDS[qualname] = {
        "qualname": qualname,
        "kind": kind,
        "module": module,
        "parent": parent,
        # Dunder-named modules (__future__) are documented modules, not data-model dunders.
        "is_dunder": kind != "module" and is_dunder(short_name),
        "signature": signature,
        "sig_source": signature_source,
        "doc_own": has_own_doc,
        "doc_resolved": has_resolved_doc,
        "doc_firstline": first_line,
        "aliases": [],
    }


def process(
    entity: object,
    qualname: str,
    parent: str,
    module_name: str,
    short_name: str,
    in_class: bool,
    include_dunders: bool,
    include_private: bool,
) -> None:
    """Record an entity (deduping re-exports by identity) and recurse into a class's members."""
    if isinstance(entity, (staticmethod, classmethod)):
        entity = entity.__func__  # vars() yields the raw wrapper, which hides the signature/doc
    kind = kind_of(entity, in_class)
    if kind == "data":
        # Value-typed: identity is NOT meaningful (small ints / interned strings
        # share id() across the whole stdlib), so no id-dedup and no recursion.
        if qualname not in RECORDS:
            record(qualname, kind, module_name, parent, entity, short_name)
        return
    object_id = id(entity)
    if object_id in SEEN:
        attach(SEEN[object_id], qualname)  # re-export under another name
        return
    SEEN[object_id] = qualname
    record(qualname, kind, module_name, parent, entity, short_name)
    _, pending_names = PENDING.pop(object_id, (None, []))
    for alias, *_ in pending_names:
        attach(qualname, alias)
    # Recurse into a class's OWN members only (mirrors "document where defined").
    if kind in {"class", "exception"}:
        own_qualname = getattr(entity, "__qualname__", None)
        for child_name, child_value in sorted(vars(entity).items()):
            if (is_dunder(child_name) and not include_dunders) or (is_private(child_name) and not include_private):
                continue
            child = child_value.__func__ if isinstance(child_value, (staticmethod, classmethod)) else child_value
            child_qualname = getattr(child, "__qualname__", None)
            if (
                own_qualname is not None
                and child_qualname is not None
                and (isinstance(child, type) or inspect.isroutine(child))
                and child_qualname != f"{own_qualname}.{child_name}"
            ):
                # A reference to something defined elsewhere (HTTPConnection.response_class
                # -> HTTPResponse): alias it rather than let it steal canonical identity.
                note_alias(child, f"{qualname}.{child_name}", module_name, qualname, child_name, True)
                continue
            process(
                child,
                f"{qualname}.{child_name}",
                qualname,
                module_name,
                child_name,
                True,
                include_dunders,
                include_private,
            )


def walk_module(module: ModuleType, include_dunders: bool, include_private: bool) -> list[str]:
    """Record every own, non-imported member of a module; return the members that failed."""
    module_name = module.__name__
    failures: list[str] = []
    # vars() (not dir()+getattr) so we don't trigger lazy __getattr__ / property side effects.
    for name, value in sorted(vars(module).items()):
        if (is_dunder(name) and not include_dunders) or (is_private(name) and not include_private):
            continue
        if inspect.ismodule(value):  # imported module ref (ast.sys, os.path); roster handles real modules
            continue
        try:
            owner = getattr(value, "__module__", None)
            # Identity-based aliasing is meaningless for value types (data), so a re-exported
            # value is recorded under the re-exporting module instead of note_alias'd.
            if owner is not None and owner != module_name and kind_of(value, False) != "data":
                note_alias(value, f"{module_name}.{name}", module_name, module_name, name, False)
                continue
            process(
                value,
                f"{module_name}.{name}",
                module_name,
                module_name,
                name,
                False,
                include_dunders,
                include_private,
            )
        except Exception as error:  # one poisoned member must not sink its siblings
            failures.append(f"{module_name}.{name} ({error!r})")
    return failures


def flush_pending(include_dunders: bool, include_private: bool) -> None:
    """Promote pending names whose canonical entity was never walked (private C modules)."""
    # process() pops the flushed entry and attaches its remaining names as aliases; walking a
    # promoted class can park new children in PENDING, so drain until stable. The extra pop is
    # belt-and-braces so the loop always shrinks even if process() takes an unexpected path.
    while PENDING:
        object_id, (entity, names) = next(iter(PENDING.items()))
        qualname, module_name, parent, short_name, in_class = names[0]
        process(entity, qualname, parent, module_name, short_name, in_class, include_dunders, include_private)
        PENDING.pop(object_id, None)


def main() -> None:
    """Parse arguments, introspect the stdlib, write the JSONL dump, and gate on size."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", default="stdlib_api.jsonl")
    parser.add_argument("--include-dunders", action="store_true")
    parser.add_argument("--include-private", action="store_true")
    parser.add_argument(
        "--md-summary",
        metavar="PATH",
        help="also write the summary as Markdown here (defaults to $GITHUB_STEP_SUMMARY when that is set)",
    )
    parser.add_argument(
        "--min-entities",
        type=int,
        default=5000,
        help="sanity gate: exit non-zero if fewer than N records were "
        "produced (a near-empty dump means the build is broken)",
    )
    args = parser.parse_args()

    scanned = 0
    failed: list[str] = []
    for name, module in roster(args.include_private):
        scanned += 1
        if module is None:
            failed.append(name)
            continue
        record(name, "module", name, name.rpartition(".")[0] or None, module, name.rpartition(".")[-1])
        try:
            failed.extend(walk_module(module, args.include_dunders, args.include_private))
        except Exception as error:
            failed.append(f"{name} (walk: {error!r})")
    # Re-exports whose defining module was never walked (functools.reduce lives in the
    # private _functools) would otherwise vanish: promote them to canonical records now.
    flush_pending(args.include_dunders, args.include_private)

    records = sorted(RECORDS.values(), key=lambda entry: entry["qualname"])
    # Default encoding is cp1252 on Windows (crashes on non-ASCII docstrings) and text
    # mode there translates \n -> \r\n; pin UTF-8 + LF so every cell emits identical bytes.
    with Path(args.output).open("w", encoding="utf-8", newline="\n") as out_file:
        out_file.writelines(json.dumps(entry) + "\n" for entry in records)

    stats = _stats(records, scanned, failed)
    _text_summary(stats, args.output)
    markdown_path = args.md_summary or os.environ.get("GITHUB_STEP_SUMMARY")
    if markdown_path:
        _markdown_summary(stats, markdown_path)

    # Gate last, after the output and summaries are written, so a broken cell still
    # uploads its dump and renders a summary before the non-zero exit fails the job.
    if len(records) < args.min_entities:
        sys.exit(
            f"\nSANITY GATE: only {len(records)} records (< --min-entities "
            f"{args.min_entities}); this build looks broken.",
        )


def _stats(records: list[Record], scanned: int, failed: list[str]) -> dict[str, Any]:
    callables = [entry for entry in records if entry["kind"] in {"function", "method"}]
    return {
        "total_records": len(records),
        "scanned": scanned,
        "failed": failed,
        "kinds": Counter(entry["kind"] for entry in records),
        "total_callables": len(callables),
        "with_signature": sum(1 for entry in callables if entry["signature"]),
        "with_docstring": sum(1 for entry in records if entry["doc_resolved"]),
        "by_module": Counter(entry["qualname"].partition(".")[0] for entry in records),
    }


def _percent(part: int, whole: int) -> str:
    return f"{100 * part // whole}%" if whole else "n/a"


def _text_summary(stats: dict[str, Any], output_path: str) -> None:
    print("\n=== stdlib introspection summary =========================")
    print(f"Python {sys.version.split()[0]} on {sys.platform}")
    print(f"modules scanned        : {stats['scanned']}  ({len(stats['failed'])} not introspectable here)")
    print(f"total entities         : {stats['total_records']}")
    print("  by kind              : " + ", ".join(f"{kind}={count}" for kind, count in stats["kinds"].most_common()))
    if stats["total_callables"]:
        print(
            f"callables w/ signature : {stats['with_signature']}/{stats['total_callables']}  "
            f"({_percent(stats['with_signature'], stats['total_callables'])})",
        )
    if stats["total_records"]:
        print(
            f"entities w/ docstring  : {stats['with_docstring']}/{stats['total_records']}  "
            f"({_percent(stats['with_docstring'], stats['total_records'])})",
        )
    print(f"\ntop {TOP_MODULES} modules by entity count:")
    for module_name, count in stats["by_module"].most_common(TOP_MODULES):
        print(f"  {count:5d}  {module_name}")
    if stats["failed"]:
        shown = ", ".join(stats["failed"][:FAILED_PREVIEW])
        more = f"  (+{len(stats['failed']) - FAILED_PREVIEW} more)" if len(stats["failed"]) > FAILED_PREVIEW else ""
        print(f"\nnot introspectable on this build ({len(stats['failed'])}): {shown}{more}")
    print(f"\nwrote {stats['total_records']} records -> {output_path}")
    print("=" * 58)


def _markdown_summary(stats: dict[str, Any], summary_path: str) -> None:
    python_version = sys.version.split()[0]
    lines = [
        f"## stdlib introspection — Python {python_version} on `{sys.platform}`",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| platform | `{platform.platform()}` |",
        f"| modules scanned | {stats['scanned']} |",
        f"| modules not introspectable | {len(stats['failed'])} |",
        f"| total entities | {stats['total_records']} |",
    ]
    if stats["total_callables"]:
        lines.append(
            f"| callables w/ signature | {stats['with_signature']}/{stats['total_callables']} "
            f"({_percent(stats['with_signature'], stats['total_callables'])}) |",
        )
    lines.append(
        f"| entities w/ docstring | {stats['with_docstring']}/{stats['total_records']} "
        f"({_percent(stats['with_docstring'], stats['total_records'])}) |",
    )

    lines += ["", "### Entities by kind", "", "| kind | count |", "| --- | --- |"]
    lines += [f"| {kind} | {count} |" for kind, count in stats["kinds"].most_common()]

    lines += ["", "### Top modules by entity count", "", "| module | entities |", "| --- | --- |"]
    lines += [f"| `{module_name}` | {count} |" for module_name, count in stats["by_module"].most_common(TOP_MODULES)]

    failed = stats["failed"]
    lines += ["", f"### Not introspectable on this build ({len(failed)})", ""]
    lines.append(", ".join(f"`{module_name}`" for module_name in sorted(failed)) if failed else "_none_")
    lines.append("")

    # Append: $GITHUB_STEP_SUMMARY is an append target, and the file is fresh per step.
    # newline="\n" keeps the summary byte-identical on the Windows runner.
    with Path(summary_path).open("a", encoding="utf-8", newline="\n") as summary_file:
        summary_file.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
