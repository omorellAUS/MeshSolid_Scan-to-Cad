#!/usr/bin/env python3
"""Score the synthetic demo families with one command.

    python scripts/score_demo_parts.py --out DIR [--variants N] [--seed S] [--families a,b]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meshsolid.demo_parts import PRISMATIC_FAMILIES, fast_params, iter_parts, score_parts  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python scripts/score_demo_parts.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.02)
    ap.add_argument("--tilt", type=float, default=3.0)
    ap.add_argument("--resolution", default="low", choices=("low", "medium", "high"))
    ap.add_argument("--families", default=None)
    ap.add_argument("--builder", default=None, choices=("auto", "prismatic", "extrude", "local"))
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args(argv)
    families = None if not args.families else tuple(x.strip() for x in args.families.split(",") if x.strip())
    try:
        parts = list(iter_parts(variants=args.variants, seed=args.seed, noise=args.noise, tilt_deg=args.tilt,
                                resolution=args.resolution, families=families))
    except KeyError as exc:
        raise SystemExit(str(exc)) from exc
    params = fast_params()
    builder = args.builder
    if builder is None and families and set(families) <= set(PRISMATIC_FAMILIES):
        builder = "prismatic"
    if builder:
        params.builder = builder
    if args.full:
        from meshsolid.pipeline import Params
        params = Params(time_budget_s=90.0, accuracy="machined", builder=builder or "auto")
    return score_parts(parts, args.out, params=params)


if __name__ == "__main__":
    main()
