"""Open the V2 world or one of its physics checks."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m hma.world", description=__doc__)
    parser.add_argument(
        "--scene",
        choices=("empty", "drop", "slide", "collision"),
        default="empty",
        help="start on the empty ground plane or load a test scene",
    )
    parser.add_argument(
        "--device",
        choices=("cuda:0", "cpu"),
        default="cuda:0",
        help="use the first CUDA GPU (default, requires the gpu extra) or CPU reference physics",
    )
    args = parser.parse_args()

    from hma.world.physics import World
    from hma.world.viewer import run

    try:
        world = World(args.scene, device=args.device)
        run(world)
    except RuntimeError as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
