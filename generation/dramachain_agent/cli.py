"""``dramachain-agent`` command line.

Each sub-command is a module exposing ``main(argv)`` (plain or ``async``); the
arguments after the sub-command name are forwarded to it unchanged.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import importlib.util
import inspect
import sys
from dataclasses import dataclass

from dramachain_agent import __version__


@dataclass(frozen=True)
class Command:
    module: str
    help: str
    extra: str | None = None                # optional-dependency extra the command needs
    requires: tuple[str, ...] = ()          # import names provided by that extra


COMMANDS: dict[str, Command] = {
    "batch": Command(
        "dramachain_agent.batch",
        "Cartesian-product batch run (LLM x image x video x script)",
    ),
    "shared": Command(
        "dramachain_agent.shared_batch",
        "Shared-stage batch run: fixed upstream stages run once, variable stages fork",
    ),
    "web": Command(
        "dramachain_agent.web.server",
        "Web workbench (needs the [web] extra)",
        extra="web",
        requires=("fastapi", "uvicorn", "python_multipart"),
    ),
    "export": Command(
        "dramachain_agent.export.cli",
        "Export run directories as DramaChain evaluation samples (JSONL)",
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dramachain-agent",
        description="DramaChain Agent: multi-agent short-drama generation "
                    "(script -> storyboard -> images -> video).",
        epilog="Run 'dramachain-agent COMMAND --help' for the options of a command.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    for name, cmd in COMMANDS.items():
        sub.add_parser(name, help=cmd.help, add_help=False)
    return parser


def _missing(modules: tuple[str, ...]) -> list[str]:
    missing = []
    for name in modules:
        try:
            found = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            missing.append(name)
    return missing


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in COMMANDS:
        parser = build_parser()
        parser.parse_args(argv)  # handles --help / --version, rejects unknown commands
        parser.print_help()
        return 2

    name, rest = argv[0], argv[1:]
    cmd = COMMANDS[name]
    if cmd.requires and _missing(cmd.requires):
        print(f"dramachain-agent {name} needs the optional {cmd.extra} dependencies; from the generation/ "
              f'directory run: uv sync --extra {cmd.extra}  (or: pip install -e ".[{cmd.extra}]")', file=sys.stderr)
        return 1

    result = importlib.import_module(cmd.module).main(rest)
    if inspect.iscoroutine(result):
        result = asyncio.run(result)
    return result if isinstance(result, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
