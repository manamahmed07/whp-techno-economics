"""Command-line interface: ``whp-econ project.json [options]``."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from . import __version__
from .model import evaluate
from .montecarlo import run_monte_carlo
from .report import format_summary, load_project_file
from .sensitivity import break_even, tornado

__all__ = ["main", "build_parser"]


def build_parser() -> argparse.ArgumentParser:
    """Argument parser for the ``whp-econ`` command."""
    parser = argparse.ArgumentParser(
        prog="whp-econ",
        description=(
            "Investment appraisal of a waste-heat-to-power project: NPV, IRR, "
            "payback and LCOE from a JSON project file, with optional "
            "sensitivity, break-even and Monte Carlo analysis."
        ),
    )
    parser.add_argument("project", help="path to the project JSON file")
    parser.add_argument(
        "--monte-carlo", type=int, default=0, metavar="N",
        help="run N Monte Carlo samples using the 'uncertainty' section of the file",
    )
    parser.add_argument("--seed", type=int, default=None, help="random seed for Monte Carlo")
    parser.add_argument(
        "--tornado", type=float, default=None, metavar="PCT",
        help="print a one-at-a-time sensitivity table with each input varied by +/-PCT %%",
    )
    parser.add_argument(
        "--break-even", action="append", default=[], metavar="INPUT",
        help="solve for the value of INPUT at which after-tax project NPV = 0 "
             "(may be repeated), e.g. electricity_price_per_mwh or capital_cost",
    )
    parser.add_argument(
        "--cash-flow", action="store_true", help="print the annual cash-flow table"
    )
    parser.add_argument(
        "--csv", metavar="PATH", default=None,
        help="write the full annual cash-flow table to a CSV file",
    )
    parser.add_argument(
        "--no-formula", action="store_true", help="omit the LCOE formula text"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        project = load_project_file(args.project)
    except (OSError, ValueError) as exc:
        print(f"error: cannot load {args.project}: {exc}", file=sys.stderr)
        return 2

    if project.description:
        print(project.description)
        print()
    results = evaluate(project.inputs)
    print(format_summary(results, show_formula=not args.no_formula))

    if args.cash_flow:
        print()
        print("Annual cash flows (currency units of the inputs)")
        print(results.cash_flows.format())
    if args.csv:
        results.cash_flows.to_csv(args.csv)
        print()
        print(f"Cash-flow table written to {args.csv}")

    try:
        if args.tornado is not None:
            print()
            print(tornado(project.inputs, variation=args.tornado / 100.0).format())

        for name in args.break_even:
            be = break_even(project.inputs, name)
            print()
            if be.value is None:
                print(f"Break-even {name}: not found ({be.reason})")
            else:
                print(
                    f"Break-even {name} (after-tax project NPV = 0): {be.value:,.4f} "
                    f"(base value {float(project.inputs.get_parameter(name)):,.4f})"
                )

        if args.monte_carlo:
            if not project.distributions:
                print(
                    "error: --monte-carlo needs an 'uncertainty' section in the project file",
                    file=sys.stderr,
                )
                return 2
            mc = run_monte_carlo(
                project.inputs,
                project.distributions,
                n_samples=args.monte_carlo,
                seed=args.seed,
                correlations=project.correlations or None,
            )
            print()
            print(mc.format())
    except (ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
