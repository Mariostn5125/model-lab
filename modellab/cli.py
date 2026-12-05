"""Standard-library command-line entry point."""

import argparse
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Parse a command and explicitly report unfinished functionality."""
    parser = argparse.ArgumentParser(
        prog="modellab", description="A test bench for local language models."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("scout", "Discover models, quantizations, and engine forks."),
        ("fit", "Estimate model VRAM and host RAM requirements."),
        ("run", "Measure speed and evaluate task suites."),
        ("report", "Write run reports and a results table."),
    ):
        commands.add_parser(name, help=description, description=description)
    args = parser.parse_args(argv)
    parser.error(f"{args.command} is not implemented yet; see docs/DESIGN.md")
