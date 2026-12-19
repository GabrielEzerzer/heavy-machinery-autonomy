"""Open the V2 world, inspect the excavator or run a physics check."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m hma.world", description=__doc__)
    parser.add_argument(
        "--scene",
        choices=("empty", "drop", "slide", "collision", "excavator", "support", "cycle"),
        default="empty",
        help="excavator inspects joints, support releases the locked machine under gravity",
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
    parser.add_argument(
        "--near-lift", action="store_true", help="run the cycle overload that lifts a track"
    )
    files = parser.add_mutually_exclusive_group()
    files.add_argument("--record", metavar="FILE", help="save a cycle and exit without a window")
    files.add_argument("--replay", metavar="FILE", help="view a saved cycle without stepping")
    args = parser.parse_args()
    if (args.record or args.replay) and args.scene != "cycle":
        parser.error("--record and --replay require --scene cycle")
    if args.replay and args.device:
        parser.error("Replay uses recorded states. Omit --device.")
    if args.near_lift and (args.scene != "cycle" or args.replay):
        parser.error("--near-lift requires a live or recorded run of --scene cycle")
    if args.side_reach and args.scene != "support":
        parser.error("--side-reach requires --scene support")

    from hma.world.physics import World
    from hma.world.viewer import run

    try:
        if args.scene == "cycle":
            from hma.world.cycle import Cycle

            world = Cycle(
                device=args.device or "cuda:0", replay=args.replay, near_lift=args.near_lift
            )
            if args.record:
                world.record(args.record)
                return
        elif args.scene == "excavator":
            from hma.world.excavator import Excavator

            if args.device == "cuda:0":
                parser.error("Excavator inspection has no dynamics. Omit --device.")
            world = Excavator()
        else:
            world = World(args.scene, device=args.device or "cuda:0", side_reach=args.side_reach)
        run(world)
    except (RuntimeError, ValueError, OSError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
