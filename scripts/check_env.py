"""Check the environment on the Mac or the GPU box (implementation plan, Phase 1a/1b).

Prints versions, the device, whether the PhoBERT tokenizer is fast, the time for one
training step of a token-classification model, and a VnCoreNLP test if Java is set up.
Exits non-zero if a required check fails.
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


def check_device() -> str:
    import torch

    device = get_device()
    print(f"device        {device}")
    if device == "cuda":
        print(f"gpu           {torch.cuda.get_device_name(0)}, "
              f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
        print(f"bf16          {torch.cuda.is_bf16_supported()}")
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
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()

    def step() -> float:
        start = time.perf_counter()
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
            loss = model(input_ids=input_ids, labels=labels).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()
        return time.perf_counter() - start

    step()  # warm-up
    elapsed = sum(step() for _ in range(3)) / 3
    print(f"train step    {elapsed:.2f}s per batch of {batch_size}x{seq_len} (bf16={use_bf16})")
    if device == "cuda":
        print(f"peak memory   {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


def check_vncorenlp() -> None:
    from src.data.segment import get_vncorenlp, vncorenlp_available

    if not vncorenlp_available():
        print("vncorenlp     not installed (run scripts/setup_vncorenlp.py; not needed on the GPU box)")
        return
    print(f"vncorenlp     {get_vncorenlp().word_segment('Pin trâu, camera chụp đẹp')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="vinai/phobert-base-v2")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--skip-phobert", action="store_true")
    args = parser.parse_args()

    check_versions()
    device = check_device()
    if not args.skip_phobert:
        check_phobert(args.model, device, args.batch_size, args.seq_len)
    check_vncorenlp()
    print("OK")


if __name__ == "__main__":
    main()
