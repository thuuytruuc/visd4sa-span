"""Train stage 2 (polarity per span): majority baseline, LR + TF-IDF (SYS-ML) or PhoBERT (SYS-DL). Spec §5.5."""
import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["majority", "lr", "phobert"], required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    raise NotImplementedError


if __name__ == "__main__":
    main()
