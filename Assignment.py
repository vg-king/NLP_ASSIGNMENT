"""
BERT Part 2: Long Sequence Limitation — FIXED VERSION
======================================================
Fixes applied:
  1. Shuffled subsampling → balanced class distribution
  2. Class balance check printed before training
  3. CHUNK_SIZE capped at 510 (room for [CLS] + [SEP])
  4. HierarchicalBERT now uses a dedicated SentenceDataset
  5. Proper collate_fn for SentenceDataset
  6. Metrics sanity-check after evaluation

Models compared:
  - Truncated Baseline       (first 512 tokens only)
  - Sliding Window Mean Pool (chunk → BERT → mean of CLS tokens)
  - Sliding Window Max Pool  (chunk → BERT → max  of CLS tokens)
  - Hierarchical BERT        (sentence BERT → Transformer → classifier)

Metrics: Accuracy, F1, Training Time, Model Size (MB)
"""

import time
import torch
import numpy as np
import nltk
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer, BertModel, BertForSequenceClassification
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report
from collections import Counter
import warnings

warnings.filterwarnings("ignore")

# ─── Download NLTK data (needed for sentence tokenisation) ───────────────────
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
from nltk.tokenize import sent_tokenize

# ─── Config ──────────────────────────────────────────────────────────────────
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME   = "bert-base-uncased"

MAX_TOKENS   = 512          # hard BERT limit
CHUNK_SIZE   = 510          # tokens per chunk  (+ [CLS]/[SEP] = 512)
CHUNK_OVERLAP= 64           # overlap between consecutive chunks

MAX_SENTENCES= 20           # sentences kept per document (Hierarchical)
MAX_SENT_LEN = 64           # tokens per sentence (Hierarchical)

BATCH_SIZE   = 8
EPOCHS       = 3
LR           = 2e-5
SEED         = 42

NUM_TRAIN    = 500          # training samples  (increase for better results)
NUM_TEST     = 100          # test samples

print(f"Device : {DEVICE}")
print(f"Model  : {MODEL_NAME}")

# ─── Data loading ────────────────────────────────────────────────────────────
print("\n[1/6] Loading IMDb dataset …")
dataset   = load_dataset("imdb")
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)


def subsample(split: str, n: int):
    """
    FIX 1 – shuffle before selecting so both classes are represented.
    Without shuffling, the first N rows are all the same label → F1 = 0.
    """
    shuffled = dataset[split].shuffle(seed=SEED)
    return shuffled.select(range(n))


train_data = subsample("train", NUM_TRAIN)
test_data  = subsample("test",  NUM_TEST)

# FIX 2 – sanity-check class balance
print(f"\n  Train label distribution : {Counter(train_data['label'])}")
print(f"  Test  label distribution : {Counter(test_data['label'])}")
assert len(Counter(train_data["label"])) == 2, \
    "Training set has only one class! Increase NUM_TRAIN or fix the shuffle."
assert len(Counter(test_data["label"])) == 2, \
    "Test set has only one class! Increase NUM_TEST or fix the shuffle."


# ─── Datasets ────────────────────────────────────────────────────────────────

class TruncatedDataset(Dataset):
    """Baseline – truncate every document at MAX_TOKENS (512)."""

    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        enc = tokenizer(
            self.data[idx]["text"],
            max_length=MAX_TOKENS,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(self.data[idx]["label"], dtype=torch.long),
        }


class ChunkedDataset(Dataset):
    """
    Sliding-window chunking.

    FIX 3 – CHUNK_SIZE = 510 so that after prepending [CLS] and appending
    [SEP] every chunk fits within BERT's 512-token limit.
    """

    def __init__(self, data, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
        self.data       = data
        self.chunk_size = chunk_size
        self.stride     = max(1, chunk_size - overlap)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text  = self.data[idx]["text"]
        label = self.data[idx]["label"]

        # Tokenise without special tokens first
        enc    = tokenizer(text, add_special_tokens=False, return_tensors="pt")
        tokens = enc["input_ids"].squeeze(0)          # (total_tokens,)

        cls_id = tokenizer.cls_token_id
        sep_id = tokenizer.sep_token_id

        chunks_ids, chunks_mask = [], []
        positions = range(0, max(1, len(tokens) - self.chunk_size + 1), self.stride)

        for start in positions:
            chunk = tokens[start : start + self.chunk_size]

            # Add [CLS] … [SEP]  → max length = chunk_size + 2 = 512
            chunk_with_special = torch.cat([
                torch.tensor([cls_id]),
                chunk,
                torch.tensor([sep_id]),
            ])

            target_len = self.chunk_size + 2           # 512
            pad_len    = target_len - len(chunk_with_special)

            padded = torch.cat([
                chunk_with_special,
                torch.zeros(pad_len, dtype=torch.long),
            ])
            mask = torch.cat([
                torch.ones(len(chunk_with_special), dtype=torch.long),
                torch.zeros(pad_len, dtype=torch.long),
            ])

            chunks_ids.append(padded)
            chunks_mask.append(mask)

        return {
            "input_ids":      torch.stack(chunks_ids),   # (C, 512)
            "attention_mask": torch.stack(chunks_mask),  # (C, 512)
            "label":          torch.tensor(label, dtype=torch.long),
            "num_chunks":     len(chunks_ids),
        }


class SentenceDataset(Dataset):
    """
    FIX 4 – Dedicated dataset for HierarchicalBERT.
    Splits each document into sentences and encodes them individually.
    """

    def __init__(self, data, max_sentences=MAX_SENTENCES, max_sent_len=MAX_SENT_LEN):
        self.data          = data
        self.max_sentences = max_sentences
        self.max_sent_len  = max_sent_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text  = self.data[idx]["text"]
        label = self.data[idx]["label"]

        sentences = sent_tokenize(text)[: self.max_sentences]

        all_ids, all_masks = [], []
        for sent in sentences:
            enc = tokenizer(
                sent,
                max_length=self.max_sent_len,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
            all_ids.append(enc["input_ids"].squeeze(0))
            all_masks.append(enc["attention_mask"].squeeze(0))

        # Pad to max_sentences with zero tensors
        pad_needed = self.max_sentences - len(sentences)
        for _ in range(pad_needed):
            all_ids.append(torch.zeros(self.max_sent_len, dtype=torch.long))
            all_masks.append(torch.zeros(self.max_sent_len, dtype=torch.long))

        return {
            "input_ids":      torch.stack(all_ids),    # (max_sentences, max_sent_len)
            "attention_mask": torch.stack(all_masks),  # (max_sentences, max_sent_len)
            "label":          torch.tensor(label, dtype=torch.long),
        }


# ─── Models ──────────────────────────────────────────────────────────────────

class TruncatedBERT(nn.Module):
    """Standard BERT fine-tuned classifier. Baseline."""

    def __init__(self):
        super().__init__()
        self.bert = BertForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=2, ignore_mismatched_sizes=True
        )

    def forward(self, input_ids, attention_mask, labels=None):
        return self.bert(input_ids=input_ids, attention_mask=attention_mask, labels=labels)


class SlidingWindowBERT(nn.Module):
    """
    Each chunk is passed through BERT independently.
    The [CLS] embeddings of all chunks are aggregated (mean or max) and
    fed to a linear classifier.
    """

    def __init__(self, pool: str = "mean"):
        super().__init__()
        assert pool in ("mean", "max")
        self.pool       = pool
        self.bert       = BertModel.from_pretrained(MODEL_NAME)
        self.classifier = nn.Linear(self.bert.config.hidden_size, 2)
        self.dropout    = nn.Dropout(0.1)

    def forward(self, input_ids, attention_mask, labels=None):
        """
        input_ids      : (B, C, L)
        attention_mask : (B, C, L)
        """
        B, C, L = input_ids.shape

        ids  = input_ids.view(B * C, L)
        mask = attention_mask.view(B * C, L)

        out     = self.bert(input_ids=ids, attention_mask=mask)
        cls_emb = out.last_hidden_state[:, 0, :]   # (B*C, H)
        cls_emb = cls_emb.view(B, C, -1)           # (B, C, H)

        if self.pool == "mean":
            pooled = cls_emb.mean(dim=1)            # (B, H)
        else:
            pooled = cls_emb.max(dim=1).values      # (B, H)

        logits = self.classifier(self.dropout(pooled))  # (B, 2)

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)

        return loss, logits


class HierarchicalBERT(nn.Module):
    """
    Two-level hierarchy:
      Level 1 – BERT encodes each sentence → sentence embedding ([CLS]).
      Level 2 – Transformer Encoder over sentence embeddings → doc embedding.
    Uses SentenceDataset (not ChunkedDataset).
    """

    def __init__(self, max_sentences: int = MAX_SENTENCES):
        super().__init__()
        self.bert      = BertModel.from_pretrained(MODEL_NAME)
        hidden         = self.bert.config.hidden_size

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=8, batch_first=True, dropout=0.1
        )
        self.doc_transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.classifier      = nn.Linear(hidden, 2)
        self.dropout         = nn.Dropout(0.1)

    def forward(self, input_ids, attention_mask, labels=None):
        """
        input_ids      : (B, S, L)   S = max_sentences, L = max_sent_len
        attention_mask : (B, S, L)
        """
        B, S, L = input_ids.shape

        ids  = input_ids.view(B * S, L)
        mask = attention_mask.view(B * S, L)

        out      = self.bert(input_ids=ids, attention_mask=mask)
        sent_emb = out.last_hidden_state[:, 0, :]   # (B*S, H)
        sent_emb = sent_emb.view(B, S, -1)          # (B, S, H)

        doc_emb = self.doc_transformer(sent_emb)    # (B, S, H)
        doc_rep = doc_emb[:, 0, :]                  # (B, H)  — first position

        logits = self.classifier(self.dropout(doc_rep))  # (B, 2)

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)

        return loss, logits


# ─── Collate functions ───────────────────────────────────────────────────────

def collate_truncated(batch):
    return {
        "input_ids":      torch.stack([b["input_ids"]      for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "label":          torch.stack([b["label"]          for b in batch]),
    }


def collate_chunked(batch):
    """Pad all samples in the batch to the same number of chunks."""
    max_chunks = max(b["num_chunks"] for b in batch)
    seq_len    = batch[0]["input_ids"].shape[1]          # 512

    padded_ids, padded_mask, labels = [], [], []
    for b in batch:
        C   = b["num_chunks"]
        ids = b["input_ids"]
        msk = b["attention_mask"]
        pad = max_chunks - C
        if pad > 0:
            ids = torch.cat([ids, torch.zeros(pad, seq_len, dtype=torch.long)], dim=0)
            msk = torch.cat([msk, torch.zeros(pad, seq_len, dtype=torch.long)], dim=0)
        padded_ids.append(ids)
        padded_mask.append(msk)
        labels.append(b["label"])

    return {
        "input_ids":      torch.stack(padded_ids),
        "attention_mask": torch.stack(padded_mask),
        "label":          torch.stack(labels),
    }


def collate_sentence(batch):
    """Simple stack — every sample already padded to (max_sentences, max_sent_len)."""
    return {
        "input_ids":      torch.stack([b["input_ids"]      for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "label":          torch.stack([b["label"]          for b in batch]),
    }


# ─── Utilities ───────────────────────────────────────────────────────────────

def get_model_size_mb(model: nn.Module) -> float:
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    return round(total / (1024 ** 2), 2)


def train_and_eval(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader:  DataLoader,
    epochs:       int  = EPOCHS,
    lr:           float = LR,
    is_truncated: bool  = False,
) -> dict:
    """Train `model`, evaluate on `test_loader`, return metrics dict."""

    model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # ── Training ──
    model.train()
    t0 = time.time()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in train_loader:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            lbl  = batch["label"].to(DEVICE)

            optimizer.zero_grad()

            if is_truncated:
                out  = model(ids, mask, labels=lbl)
                loss = out.loss
            else:
                loss, _ = model(ids, mask, labels=lbl)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"    Epoch {epoch + 1}/{epochs}  Loss: {avg_loss:.4f}")

    train_time = time.time() - t0

    # ── Evaluation ──
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in test_loader:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            lbl  = batch["label"].to(DEVICE)

            if is_truncated:
                out    = model(ids, mask)
                logits = out.logits
            else:
                _, logits = model(ids, mask)

            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(lbl.cpu().numpy())

    # FIX 5 – full classification report for transparency
    print("\n    Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=["Negative", "Positive"]))

    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, average="binary")
    sz  = get_model_size_mb(model)

    return {
        "accuracy":      round(acc, 4),
        "f1":            round(f1, 4),
        "train_time_s":  round(train_time, 2),
        "model_size_mb": sz,
    }


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    results = {}

    # ── 1. Truncated Baseline ─────────────────────────────────────────────
    print("\n[2/6] Training Truncated Baseline …")
    trunc_train = DataLoader(
        TruncatedDataset(train_data),
        batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_truncated,
    )
    trunc_test = DataLoader(
        TruncatedDataset(test_data),
        batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_truncated,
    )
    trunc_model = TruncatedBERT()
    results["Truncated (Baseline)"] = train_and_eval(
        trunc_model, trunc_train, trunc_test, is_truncated=True
    )
    del trunc_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ── 2. Sliding Window – Mean Pooling ──────────────────────────────────
    print("\n[3/6] Training Sliding Window (Mean Pooling) …")
    chunk_train = DataLoader(
        ChunkedDataset(train_data),
        batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_chunked,
    )
    chunk_test = DataLoader(
        ChunkedDataset(test_data),
        batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_chunked,
    )
    mean_model = SlidingWindowBERT(pool="mean")
    results["Sliding Window (Mean Pool)"] = train_and_eval(mean_model, chunk_train, chunk_test)
    del mean_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ── 3. Sliding Window – Max Pooling ───────────────────────────────────
    print("\n[4/6] Training Sliding Window (Max Pooling) …")
    max_model = SlidingWindowBERT(pool="max")
    results["Sliding Window (Max Pool)"] = train_and_eval(max_model, chunk_train, chunk_test)
    del max_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ── 4. Hierarchical BERT ──────────────────────────────────────────────
    print("\n[5/6] Training Hierarchical BERT (Extension) …")
    hier_train = DataLoader(
        SentenceDataset(train_data),   # FIX 4 – correct dataset
        batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_sentence,
    )
    hier_test = DataLoader(
        SentenceDataset(test_data),
        batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_sentence,
    )
    hier_model = HierarchicalBERT(max_sentences=MAX_SENTENCES)
    results["Hierarchical BERT"] = train_and_eval(hier_model, hier_train, hier_test)
    del hier_model

    # ── Final Summary ─────────────────────────────────────────────────────
    print("\n[6/6] Summary")
    sep = "=" * 72
    print(sep)
    print(f"{'Method':<30} {'Acc':>8} {'F1':>8} {'Time(s)':>10} {'Size(MB)':>10}")
    print(sep)
    for name, r in results.items():
        print(
            f"{name:<30} {r['accuracy']:>8.4f} {r['f1']:>8.4f}"
            f" {r['train_time_s']:>10} {r['model_size_mb']:>10}"
        )
    print(sep)

    return results


if __name__ == "__main__":
    main()