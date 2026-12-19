"""Open the V2 world, inspect the excavator or run a physics check."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m hma.world", description=__doc__)
    parser.add_argument(
        "--scene",
        choices=("empty", "drop", "slide", "collision", "excavator"),
        default="empty",
        help="excavator opens the stationary joint inspector",
    )
    parser.add_argument(
        "--device",
        choices=("cuda:0", "cpu"),
        help="dynamics backend (default cuda:0). The joint inspector uses native MuJoCo.",
    )
    args = parser.parse_args()

    from hma.world.physics import World
    from hma.world.viewer import run

    try:
        if args.scene == "excavator":
            from hma.world.excavator import Excavator

            if args.device == "cuda:0":
                parser.error("Excavator inspection has no dynamics. Omit --device.")
            world = Excavator()
        else:
            world = World(args.scene, device=args.device or "cuda:0")
        run(world)
    except RuntimeError as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
