"""Check the environment on the laptop or the GPU box (implementation plan, Phase 1a/1b).

Prints versions, the device, whether the PhoBERT tokenizer is fast, the time and peak
VRAM of one fp16 training step at the worst-case shape (16 x 256), and a VnCoreNLP test
if it is installed. Exits non-zero if a check raises.
"""
import argparse
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import get_device  # noqa: E402

NUM_STAGE1_LABELS = 21


def check_versions() -> None:
    import sklearn
    import torch
    import transformers

    print(f"python        {platform.python_version()} ({platform.machine()}, {platform.system()})")
    print(f"torch         {torch.__version__}")
    print(f"transformers  {transformers.__version__}")
    print(f"scikit-learn  {sklearn.__version__}")


def check_device(allow_mps: bool) -> str:
    import torch

    device = get_device(allow_mps=allow_mps)
    print(f"device        {device}")
    if device == "cuda":
        print(f"gpu           {torch.cuda.get_device_name(0)}, "
              f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB, CUDA {torch.version.cuda}")
    return device


def check_phobert(model_name: str, device: str, batch_size: int, seq_len: int) -> None:
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    print(f"tokenizer     {type(tok).__name__}, is_fast={tok.is_fast}")
    sample = "kiểu_dáng thì đẹp , nhân_viên phục_vụ rất nhiệt_tình"
    print(f"subwords      {tok.tokenize(sample)}")

    model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=NUM_STAGE1_LABELS).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    input_ids = torch.randint(5, tok.vocab_size, (batch_size, seq_len), device=device)
    labels = torch.randint(0, NUM_STAGE1_LABELS, (batch_size, seq_len), device=device)
    use_fp16 = device == "cuda"  # spec §5.5: always fp16 on the GPU
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    def step() -> float:
        start = time.perf_counter()
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_fp16):
            loss = model(input_ids=input_ids, labels=labels).loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()
        return time.perf_counter() - start

    step()  # warm-up
    elapsed = sum(step() for _ in range(3)) / 3
    print(f"train step    {elapsed:.2f}s per batch of {batch_size}x{seq_len} (fp16={use_fp16})")
    if device == "cuda":
        print(f"peak memory   {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB "
              "(fixed padding to 256; real batches use dynamic padding and need less)")


def check_vncorenlp() -> None:
    from src.data.segment import get_vncorenlp, vncorenlp_available

    if not vncorenlp_available():
        print("vncorenlp     not installed (laptop: run scripts/setup_vncorenlp.py; not needed on the GPU box)")
        return
    print(f"vncorenlp     {get_vncorenlp().word_segment('Pin trâu, camera chụp đẹp')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="vinai/phobert-base")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--skip-phobert", action="store_true")
    parser.add_argument("--mps", action="store_true", help="use MPS on a Mac (debugging only)")
    args = parser.parse_args()

    check_versions()
    device = check_device(args.mps)
    if not args.skip_phobert:
        check_phobert(args.model, device, args.batch_size, args.seq_len)
    check_vncorenlp()
    print("OK")


if __name__ == "__main__":
    main()
