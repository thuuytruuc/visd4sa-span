"""Aligned tokenization on raw text (P2), boundary snapping (P3), BIO tagging + round-trip check. Spec §5.2."""
import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/raw")
    args = parser.parse_args()
    raise NotImplementedError


if __name__ == "__main__":
    main()
