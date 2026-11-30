"""Entry point for training and evaluating the UAV-only experiment."""

import argparse


def main():
    from .pipeline import STAGES, evaluate_experiment, train_experiment
    from .wind.trunk_operators import TRUNK_TYPES

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="train the shared PPO and both reconstruction operators")
    train.add_argument("--data-root", required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--profile", choices=("server", "smoke"), default="server")
    train.add_argument("--config", help="optional JSON overrides for the selected profile")
    train.add_argument("--device", default="auto", help="reconstruction device; PPO always uses CPU")
    train.add_argument("--threads", type=int, default=2)
    train.add_argument("--seed", type=int)
    train.add_argument("--trunk", choices=TRUNK_TYPES)
    train.add_argument("--stage", choices=("all", *STAGES), default="all")
    train.add_argument("--resume", action="store_true", help="skip verified completed stages")
    test = commands.add_parser("evaluate", help="evaluate a trained policy on paired held-out missions")
    test.add_argument("--run", required=True)
    test.add_argument("--device", help="override the saved reconstruction device")
    test.add_argument("--threads", type=int, default=2)
    test.add_argument("--classical", action="store_true", help="write separate CFD graph-planner comparisons")
    test.add_argument("--cfd-only", action="store_true", help="diagnostic: freeze the pre-adaptation PPO")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    try:
        (train_experiment if args.command == "train" else evaluate_experiment)(args)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"uavrec: {exc}\n")


if __name__ == "__main__":
    main()
