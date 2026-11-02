"""Vietnamese word segmentation with VnCoreNLP RDRSegmenter, per segment between span cut points (P4, spec §5.3)."""
import os
import platform
import subprocess
from functools import lru_cache
from pathlib import Path

VNCORENLP_DIR = Path(__file__).resolve().parents[2] / "vncorenlp"
JAR_NAME = "VnCoreNLP-1.2.jar"


def ensure_java_home() -> None:
    """On macOS, default JAVA_HOME to JDK 21 when it is unset."""
    if os.environ.get("JAVA_HOME") or platform.system() != "Darwin":
        return
    try:
        home = subprocess.check_output(["/usr/libexec/java_home", "-v", "21"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return
    os.environ["JAVA_HOME"] = home


def vncorenlp_available() -> bool:
    return (VNCORENLP_DIR / JAR_NAME).exists() and (VNCORENLP_DIR / "models" / "wordsegmenter").is_dir()


@lru_cache(maxsize=1)
def get_vncorenlp(max_heap_size: str = "-Xmx2g"):
    """Load VnCoreNLP once per process (the JVM can only start once).

    py_vncorenlp chdirs into its model folder and never changes back, so restore cwd.
    """
    if not vncorenlp_available():
        raise FileNotFoundError(f"VnCoreNLP not found in {VNCORENLP_DIR}; run scripts/setup_vncorenlp.py")
    ensure_java_home()
    import py_vncorenlp

    cwd = os.getcwd()
    try:
        return py_vncorenlp.VnCoreNLP(
            max_heap_size=max_heap_size, annotators=["wseg"], save_dir=str(VNCORENLP_DIR)
        )
    finally:
        os.chdir(cwd)
