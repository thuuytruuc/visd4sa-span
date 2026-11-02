"""Download the VnCoreNLP jar and word-segmenter model into ./vncorenlp and test it.

py_vncorenlp.download_model() needs wget and also fetches NER/POS/parser models we
don't use, so download only what the "wseg" annotator needs.
"""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.segment import JAR_NAME, VNCORENLP_DIR, get_vncorenlp  # noqa: E402

BASE = "https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/master"
FILES = {
    JAR_NAME: JAR_NAME,
    "models/wordsegmenter/vi-vocab": "models/wordsegmenter/vi-vocab",
    "models/wordsegmenter/wordsegmenter.rdr": "models/wordsegmenter/wordsegmenter.rdr",
}


def main() -> None:
    for remote, local in FILES.items():
        dest = VNCORENLP_DIR / local
        if dest.exists():
            print(f"exists  {dest.relative_to(VNCORENLP_DIR.parent)}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"fetch   {remote}")
        urllib.request.urlretrieve(f"{BASE}/{remote}", dest)
    # py_vncorenlp checks that models/ exists; these are unused by "wseg" but keep its layout.
    for sub in ("dep", "ner", "postagger"):
        (VNCORENLP_DIR / "models" / sub).mkdir(parents=True, exist_ok=True)

    segmenter = get_vncorenlp()
    print(segmenter.word_segment("kiểu dáng thì đẹp, nhân viên phục vụ rất nhiệt tình"))


if __name__ == "__main__":
    main()
