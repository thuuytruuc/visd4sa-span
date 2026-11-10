"""PhoBERT token classification for stage 1 (M3, spec §5.5).

Labels live at three levels, and this module converts between them:
  - token (syllable): `tags` in data/processed, the level gold spans and char offsets use;
  - word (VnCoreNLP segmentation): a word takes the tag of its first syllable;
  - subword (BPE): only a word's first subword carries a label, the others get -100.

PhoBERT's tokenizer is slow, so there is no `word_ids()`: every word is tokenized on its own and the
first-subword positions are recorded. Predictions go back up the same way: word tag -> syllable tags
(B-X becomes B on the first syllable and I on the rest), BIO repair, then char offsets by the caller.

Training uses a plain loop rather than the HF Trainer: the checkpoint is chosen by span F1 on the
inference-mode dev tokens, which is a different dataset from anything the Trainer would batch.
"""
import math
import shutil
import time
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, ClassVar, Iterator, NamedTuple, Sequence

import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    get_linear_schedule_with_warmup,
)

from src.data.to_bio import TAGS, repair_bio
from src.utils import _replace

IGNORE_INDEX = -100
LABEL2ID = {tag: i for i, tag in enumerate(TAGS)}
ID2LABEL = {i: tag for tag, i in LABEL2ID.items()}


class Encoded(NamedTuple):
    input_ids: list[int]
    word_positions: list[int]  # index in input_ids of the first subword of every word that fits
    truncated: bool


def encode_words(tokenizer, words: Sequence[str], max_length: int) -> Encoded:
    """<s> subwords </s>, one word at a time. A word that does not fit is dropped whole, with all words after it."""
    ids, positions, truncated = [tokenizer.cls_token_id], [], False
    for word in words:
        subwords = tokenizer.convert_tokens_to_ids(tokenizer.tokenize(word)) or [tokenizer.unk_token_id]
        if len(ids) + len(subwords) + 1 > max_length:
            truncated = True
            break
        positions.append(len(ids))
        ids.extend(subwords)
    ids.append(tokenizer.sep_token_id)
    return Encoded(ids, positions, truncated)


@lru_cache(maxsize=8192)  # room for dev and test in both modes, which are re-scored every epoch
def encode_cached(tokenizer, words: tuple[str, ...], max_length: int) -> Encoded:
    """`encode_words` for repeated evaluation. Callers must not modify the returned lists."""
    return encode_words(tokenizer, words, max_length)


def tags_to_word_tags(tags: Sequence[str], words: Sequence[Sequence[int]]) -> list[str]:
    """A word's tag is the tag of its first syllable (gold-mode words never cross a span boundary)."""
    return [tags[word[0]] for word in words]


def word_tags_to_tags(word_tags: Sequence[str], words: Sequence[Sequence[int]], n_tokens: int) -> list[str]:
    """Syllable tags from word tags, BIO-repaired. Words with no tag (truncated comments) stay O."""
    tags = ["O"] * n_tokens
    for word, tag in zip(words, word_tags):
        if tag == "O":
            continue
        for k, i in enumerate(word):
            tags[i] = f"{tag[:2] if k == 0 else 'I-'}{tag[2:]}"
    return repair_bio(tags)


def training_example(tokenizer, record: dict, max_length: int) -> tuple[dict, bool]:
    """Collator-ready features for a gold-mode record, and whether it was truncated."""
    enc = encode_words(tokenizer, record["word_text"], max_length)
    labels = [IGNORE_INDEX] * len(enc.input_ids)
    for position, tag in zip(enc.word_positions, tags_to_word_tags(record["tags"], record["words"])):
        labels[position] = LABEL2ID[tag]
    return {"input_ids": enc.input_ids, "attention_mask": [1] * len(enc.input_ids), "labels": labels}, enc.truncated


@dataclass
class PhoBERTModel:
    """A PhoBERT model with its tokenizer and inference settings. Subclasses set `auto_model`."""
    model: torch.nn.Module
    tokenizer: object
    device: str = "cpu"
    max_length: int = 256
    batch_size: int = 16
    fp16: bool = False
    auto_model: ClassVar = None

    @torch.no_grad()
    def predict_ids(self, encoded: Sequence[Sequence[int]]) -> Iterator[tuple[list[int], list]]:
        """Yield (input indices, predicted class ids) for batches of similar length, which need less padding."""
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
        self.model.eval()
        pad = self.tokenizer.pad_token_id
        for start in range(0, len(order), self.batch_size):
            batch = order[start:start + self.batch_size]
            width = max(len(encoded[i]) for i in batch)
            input_ids = torch.tensor([list(encoded[i]) + [pad] * (width - len(encoded[i])) for i in batch], device=self.device)
            with torch.autocast(device_type=self.device, dtype=torch.float16, enabled=self.fp16):
                logits = self.model(input_ids=input_ids, attention_mask=(input_ids != pad).long()).logits
            yield batch, logits.argmax(-1).tolist()

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu", batch_size: int = 16, fp16: bool = False, max_length: int = 256):
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = cls.auto_model.from_pretrained(path).to(device).eval()
        return cls(model, tokenizer, device, max_length, batch_size, fp16)


@dataclass
class PhoBERTTagger(PhoBERTModel):
    auto_model: ClassVar = AutoModelForTokenClassification

    def predict_words(self, docs: Sequence[Sequence[str]]) -> list[list[str]]:
        """Word tags per document, only for the words that fit in max_length."""
        encoded = [encode_cached(self.tokenizer, tuple(words), self.max_length) for words in docs]
        out: list[list[str]] = [[] for _ in docs]
        id2label = self.model.config.id2label  # the checkpoint's own mapping, whatever TAGS has become since
        for batch, ids in self.predict_ids([e.input_ids for e in encoded]):
            for row, i in zip(ids, batch):
                out[i] = [id2label[row[p]] for p in encoded[i].word_positions]
        return out

    def predict_records(self, records: Sequence[dict], mode: str = "infer") -> list[list[str]]:
        """Syllable tags for processed records. "infer" uses no gold information; "gold" the gold-cut words."""
        sources = [rec if mode == "gold" else rec["infer"] for rec in records]
        word_tags = self.predict_words([src["word_text"] for src in sources])
        return [word_tags_to_tags(w, src["words"], len(src["tokens"])) for w, src in zip(word_tags, sources)]


def replace_dir(src: str | Path, dst: str | Path) -> None:
    """Move the finished directory `src` to `dst`, replacing it.

    If the move fails, `dst` is put back. The previous `dst` is deleted only once the new one is in place, so if
    even putting it back fails, or a hard kill lands between the two renames, it survives in a hidden `.old.tmp`
    directory beside `dst`.
    """
    src, dst = Path(src).resolve(), Path(dst).resolve()
    old = dst.with_name(f".{dst.name}.{uuid.uuid4().hex}.old.tmp")
    if dst.exists():
        _replace(dst, old)
    try:
        _replace(src, dst)
    except BaseException:
        if old.exists():
            _replace(old, dst)
        raise
    shutil.rmtree(old, ignore_errors=True)


def save_checkpoint(tagger: PhoBERTModel, out_dir: str | Path) -> None:
    """Replace `out_dir`. If saving fails, the previous best checkpoint stays in place (see `replace_dir`)."""
    out_dir = Path(out_dir).resolve()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_dir.with_name(f".{out_dir.name}.{uuid.uuid4().hex}.tmp")
    try:
        tagger.model.save_pretrained(tmp)
        tagger.tokenizer.save_pretrained(tmp)
        replace_dir(tmp, out_dir)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class EpochResult(NamedTuple):
    score: float  # the metric that selects the checkpoint
    fields: dict  # saved in this epoch's history row
    text: str  # printed after the loss


def train_epochs(wrapper: PhoBERTModel, features: Sequence[dict], collate_fn: Callable, config: dict, seed: int,
                 out_dir: str | Path, evaluate: Callable[[PhoBERTModel], EpochResult]) -> dict:
    """Train both PhoBERT stages and keep the epoch with the best `EpochResult.score` in `out_dir`.

    Effective batch is batch_size x gradient_accumulation_steps; `collate_fn` pads to the longest in the batch.
    """
    model, device, accumulation = wrapper.model, wrapper.device, config["gradient_accumulation_steps"]
    loader = torch.utils.data.DataLoader(
        list(features), batch_size=wrapper.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed), collate_fn=collate_fn,
    )
    total_steps = math.ceil(len(loader) / accumulation) * config["epochs"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * config["warmup_ratio"]), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=wrapper.fp16)

    history, best_score, best_epoch = [], -1.0, 0
    for epoch in range(1, config["epochs"] + 1):
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for i, batch in enumerate(loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=wrapper.fp16):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}, batch {i}")
            total_loss += loss.item()
            scaler.scale(loss / accumulation).backward()
            if i % accumulation == 0 or i == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"])
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale:  # the scale only drops when the scaler skipped this update
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        train_seconds = time.perf_counter() - t0
        result = evaluate(wrapper)
        improved = result.score > best_score
        if improved:
            best_score, best_epoch = result.score, epoch
            save_checkpoint(wrapper, out_dir)
        history.append({
            "epoch": epoch, "train_loss": total_loss / len(loader), **result.fields,
            "train_seconds": round(train_seconds, 1), "seconds": round(time.perf_counter() - t0, 1),
        })
        h = history[-1]
        print(f"epoch {epoch}/{config['epochs']} loss {h['train_loss']:.4f} {result.text} "
              f"({h['seconds']}s){' *best' if improved else ''}", flush=True)
    return {"history": history, "best_epoch": best_epoch, "best_score": best_score}


def fit(tagger: PhoBERTTagger, train: Sequence[dict], config: dict, seed: int, out_dir: str | Path,
        evaluate: Callable[[PhoBERTTagger], dict]) -> dict:
    """Train stage 1 and keep the epoch with the best dev exact micro-F1 in `out_dir`.

    `evaluate` returns stage1_scores on inference-mode dev tokens.
    """
    examples = [training_example(tagger.tokenizer, rec, tagger.max_length) for rec in train]

    def report(model: PhoBERTTagger) -> EpochResult:
        scores = evaluate(model)
        exact, partial = scores["exact"], scores["partial"]
        f1 = exact["micro"]["f1"]
        return EpochResult(f1, {
            "exact_micro_f1": f1, "exact_macro_f1": exact["macro_f1"],
            "partial_micro_f1": partial["micro"]["f1"], "partial_macro_f1": partial["macro_f1"],
        }, f"dev exact micro {f1:.4f} macro {exact['macro_f1']:.4f} partial micro {partial['micro']['f1']:.4f}")

    result = train_epochs(
        tagger, [features for features, _ in examples],
        DataCollatorForTokenClassification(tagger.tokenizer, label_pad_token_id=IGNORE_INDEX),
        config, seed, out_dir, report,
    )
    return {"history": result["history"], "best_epoch": result["best_epoch"], "best_exact_micro_f1": result["best_score"],
            "train_truncated": sum(truncated for _, truncated in examples), "train_comments": len(examples)}
