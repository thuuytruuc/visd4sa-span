"""Sample 50 dev errors per system (fixed seed) into reports/errors/dev_errors_{ml,dl}.csv. Spec §7.5."""
import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=["ml", "dl"], required=True)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    raise NotImplementedError


if __name__ == "__main__":
    main()
