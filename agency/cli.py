"""Agency CLI; importing Agency never provisions the machine."""

import argparse
import sys

from agency.interactive.commands import HARNESSES


def _is_interactive_command(argv) -> bool:
    """Whether *argv* is ``[agency options] COMMAND ...`` for a CLI Agency runs; those options
    may include ``--namespace.field=value`` overrides argparse does not know."""
    from agency.utils.agutil import launched_as_interactive_command

    return launched_as_interactive_command(["agency", *argv])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="agency")
    commands = parser.add_subparsers(dest="command", required=True)
    harnesses = commands.add_parser(
        "install-harnesses", help="Install the pinned harness CLIs where Agency looks for them"
    )
    harnesses.add_argument("names", nargs="*", help="Harnesses to install (default: all)")
    harnesses.add_argument("--force", action="store_true", help="Reinstall what is already there")
    harnesses.add_argument(
        "--target",
        choices=("linux-x64", "linux-arm64", "darwin-x64", "darwin-arm64"),
        help="Install for a specific execution target, such as linux-arm64 for Docker on Apple Silicon",
    )
    for name, (_harness, label) in HARNESSES.items():
        commands.add_parser(
            name,
            add_help=False,
            help=f"Run {label} on your terminal through Agency (see: agency --help)",
        )
    argv = sys.argv[1:] if argv is None else list(argv)
    if _is_interactive_command(argv):
        # Agency's own options precede the command; everything after it is
        # the CLI's. They run as the invoking user, never root.
        from agency.interactive.entry import main as interactive_main

        return interactive_main(argv)
    args = parser.parse_args(argv)
    try:
        if args.command == "install-harnesses":
            from agency.harness.install import install_harnesses

            target = tuple(args.target.split("-", 1)) if args.target else None
            install_harnesses(args.names, force=args.force, target=target)
            return 0
        return 1
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"agency: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
