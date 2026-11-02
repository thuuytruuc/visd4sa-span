"""Inspect problematic spans: out-of-bounds, mid-word boundaries (spec §3.5). Placeholder: replace with the original script."""
import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/raw")
    args = parser.parse_args()
    raise NotImplementedError


if __name__ == "__main__":
    main()
