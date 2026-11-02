"""Exact/partial span F1, triple F1 (oracle vs pipeline), confusion matrices, LaTeX/CSV tables. Spec §7."""
import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=["ml", "dl"], required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()
    raise NotImplementedError


if __name__ == "__main__":
    main()
