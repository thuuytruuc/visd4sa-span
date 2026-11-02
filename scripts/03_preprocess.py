"""Token-level NFC normalization (P1) and VnCoreNLP word segmentation within span boundaries (P4). Spec §5.3."""
import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segmenter", choices=["vncorenlp", "underthesea"], default="vncorenlp")
    args = parser.parse_args()
    raise NotImplementedError


if __name__ == "__main__":
    main()
