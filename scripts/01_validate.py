"""Validate raw JSONL: schema, sort spans, clip out-of-bounds ends (P3); writes reports/data_validation.json. Spec §5.1."""
import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/raw")
    args = parser.parse_args()
    raise NotImplementedError


if __name__ == "__main__":
    main()
