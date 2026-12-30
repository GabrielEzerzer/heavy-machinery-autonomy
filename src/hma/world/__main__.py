"""Open the V2 world, inspect the excavator or run a physics check."""

import argparse
import json

from hma.world.material import SOILS


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m hma.world", description=__doc__)
    parser.add_argument(
        "--scene",
        choices=(
            "empty",
            "drop",
            "slide",
            "collision",
            "excavator",
            "support",
            "cycle",
            "hydraulic",
            "dig",
        ),
        default="empty",
        help="cycle uses separate motors, hydraulic shares one engine, dig adds deformable soil",
    )
    parser.add_argument(
        "--device",
        choices=("cuda:0", "cpu"),
        help="dynamics backend (default cuda:0). The joint inspector uses native MuJoCo.",
    )
    parser.add_argument(
        "--side-reach",
        action="store_true",
        help="release the support scene with the arm extended over the left track",
    )
    case = parser.add_mutually_exclusive_group()
    case.add_argument("--near-lift", action="store_true", help="test the 2,600 kg overload")
    case.add_argument(
        "--combined", action="store_true", help="drive, lift and swing together with hydraulics"
    )
    files = parser.add_mutually_exclusive_group()
    files.add_argument("--record", metavar="FILE", help="save a cycle and exit without a window")
    files.add_argument("--replay", metavar="FILE", help="view a saved cycle without stepping")
    parser.add_argument(
        "--material", choices=SOILS, help="uniform soil for a new dig (default sand)"
    )
    frames = parser.add_argument_group("recorded dig inspection")
    frames.add_argument("--lane", type=int, help="trial machine, starting at zero")
    frames.add_argument("--tick", type=int, help="start paused at this 32 Hz tick (default 0)")
    frames.add_argument("--until", type=int, help="last tick to show, inclusive")
    frames.add_argument(
        "--json",
        action="store_true",
        help="print the starting sample or one per tick through --until, without a window",
    )
    args = parser.parse_args()
    if args.json or any(n is not None for n in (args.tick, args.until, args.lane)):
        if args.scene != "dig" or not args.replay:
            parser.error("Frame inspection requires --scene dig --replay FILE")
    cycle = args.scene in ("cycle", "hydraulic")
    if args.material and (args.scene != "dig" or args.replay):
        parser.error("--material requires a new dig")
    if (args.record or args.replay) and not cycle and args.scene != "dig":
        parser.error("--record and --replay require --scene cycle, hydraulic or dig")
    if args.replay and args.device:
        parser.error("Replay uses recorded states. Omit --device.")
    if args.near_lift and (not cycle or args.replay):
        parser.error("--near-lift requires a new run of cycle or hydraulic")
    if args.combined and (args.scene != "hydraulic" or args.replay):
        parser.error("--combined requires a new run of hydraulic")
    if args.side_reach and args.scene != "support":
        parser.error("--side-reach requires --scene support")

    from hma.world.physics import World

    try:
        if args.scene == "dig" and args.replay:
            from hma.world.playback import Playback

            tick = args.tick or 0
            until = tick if args.json and args.until is None else args.until
            world = Playback(args.replay, lane=args.lane or 0, tick=tick, until=until)
            if args.json:
                while True:
                    print(json.dumps(world.sample(), allow_nan=False))
                    if world.finished:
                        return
                    world.step()
        elif args.scene == "dig":
            from hma.world.dig import Dig

            world = Dig(device=args.device or "cuda:0", material=args.material)
        elif cycle:
            from hma.world.cycle import Cycle

            world = Cycle(
                device=args.device or "cuda:0",
                replay=args.replay,
                near_lift=args.near_lift,
                hydraulic=args.scene == "hydraulic",
                combined=args.combined,
            )
        elif args.scene == "excavator":
            from hma.world.excavator import Excavator

            if args.device == "cuda:0":
                parser.error("Excavator inspection has no dynamics. Omit --device.")
            world = Excavator()
        else:
            world = World(args.scene, device=args.device or "cuda:0", side_reach=args.side_reach)
        if args.record:
            world.record(args.record)
            return
        from hma.world.viewer import run

        run(world)
    except (RuntimeError, ValueError, OSError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
