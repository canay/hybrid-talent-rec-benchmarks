"""STEP — Sequential Trajectory of Employment Prediction.

The STEP next-job prediction model and its training/evaluation loop.

Architecture (see the paper for details):
    - Time-decay GRU cell conditioning hidden-state persistence on inter-job
      intervals (``TimeDecayGRUCell``);
    - FiLM conditioning on educational attainment (``FiLMConditioning``);
    - Attention-based sequence pooling (``AttentionPooling``);
    - Learnable temperature scaling over the candidate set
      (``LearnableTemperature``).

The shared training/evaluation infrastructure (dataset loading, ESCO/FAISS
caching, metrics) lives in ``run_comparison.py``; this module imports it.
"""

import os
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset as TorchDataset

from predictor.run_comparison import (
    device, _dl_kw, _AMP_DTYPE, NUM_DEGREE_CLASSES,
    get_cpr_models_dir, get_train_batch_size, get_train_epochs, get_train_patience,
    extract_pairs_texts, split_career_to_sequence,
    evaluate_many_to_one, get_esco_cache, save_incremental_results,
)


# ──────────────────────────────────────────────────────────
# Model components
# ──────────────────────────────────────────────────────────

class LearnableTemperature(nn.Module):
    def __init__(self, init_tau=0.07):
        super().__init__()
        self.log_tau = nn.Parameter(torch.log(torch.tensor(init_tau)))

    def forward(self):
        return torch.clamp(self.log_tau.exp(), 1e-3, 1.0)


class TimeDecayGRUCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.gru = nn.GRUCell(input_size, hidden_size)
        self.log_lambda = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x, h, delta_t):
        if isinstance(delta_t, (float, int)):
            delta_t = torch.full((x.size(0),), float(delta_t), device=x.device)
        if delta_t.dim() == 1:
            delta_t = delta_t.unsqueeze(-1)
        decay_rates = F.softplus(self.log_lambda).unsqueeze(0)
        decay_factor = torch.exp(-decay_rates * delta_t)
        return self.gru(x, h * decay_factor)


class FiLMConditioning(nn.Module):
    """Embedding-based FiLM conditioning for 5-class degree levels."""
    def __init__(self, hidden_size, num_degree_classes=5, degree_embed_dim=16):
        super().__init__()
        self.degree_embedding = nn.Embedding(num_degree_classes, degree_embed_dim)
        self.condition_net = nn.Sequential(
            nn.Linear(degree_embed_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size * 2),
        )

    def forward(self, features, degree):
        degree_emb = self.degree_embedding(degree.long())
        modulation = self.condition_net(degree_emb)
        gamma, beta = modulation.chunk(2, dim=-1)
        return gamma.tanh() * features + beta


class AttentionPooling(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attention_net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, sequence, mask=None):
        scores = self.attention_net(sequence).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=1)
        return (sequence * weights.unsqueeze(-1)).sum(dim=1), weights


def l2_normalize(x, dim=-1, eps=1e-8):
    return x / (x.norm(p=2, dim=dim, keepdim=True) + eps)


class STEP(nn.Module):
    """STEP next-job prediction model with embedding-based degree conditioning."""
    def __init__(self, input_size=768, hidden_size=64, output_size=768,
                 dropout=0.1, num_degree_classes=5, degree_embed_dim=16,
                 clamp_max=20.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.clamp_max = clamp_max
        self.time_decay_gru = TimeDecayGRUCell(input_size, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.film_conditioning = FiLMConditioning(
            hidden_size, num_degree_classes=num_degree_classes,
            degree_embed_dim=degree_embed_dim,
        )
        self.dropout = nn.Dropout(dropout)
        self.attention_pool = AttentionPooling(hidden_size)
        self.output_projection = nn.Linear(hidden_size, output_size)
        self.temperature = LearnableTemperature(0.07)
        self._initialize_weights()

    def _initialize_weights(self):
        for name, param in self.named_parameters():
            if "weight" in name and param.dim() > 1:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(self, x, timespans=None, mask=None, degree=None):
        batch_size, seq_len, _ = x.shape
        dev = x.device
        if degree is None:
            degree = torch.zeros(batch_size, dtype=torch.long, device=dev)
        if mask is None:
            mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=dev)

        hidden = torch.zeros(batch_size, self.hidden_size, device=dev)
        hidden_states = []
        for t in range(seq_len):
            time_delta = torch.clamp(timespans[:, t], 0.1, self.clamp_max) if timespans is not None else 1.0
            hidden = self.time_decay_gru(x[:, t], hidden, time_delta)
            hidden = self.layer_norm(hidden)
            hidden = self.film_conditioning(hidden, degree)
            hidden = self.dropout(hidden)
            hidden_states.append(hidden)

        hidden_sequence = torch.stack(hidden_states, dim=1)
        pooled, _ = self.attention_pool(hidden_sequence, mask)
        output = self.output_projection(pooled)
        return l2_normalize(output, dim=-1)

    def compute_similarity_logits(self, outputs, target_embeddings):
        target_embeddings = l2_normalize(target_embeddings, dim=1)
        return outputs @ target_embeddings.T / self.temperature()


# ──────────────────────────────────────────────────────────
# Sequence data preparation
# ──────────────────────────────────────────────────────────

class StepSequenceDataset(TorchDataset):
    def __init__(self, x_sequences, time_spans, target_indices, degree_flags):
        self.x = x_sequences
        self.t = time_spans
        self.y = target_indices
        self.degree = degree_flags

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return {"x": self.x[idx], "t": self.t[idx], "y": self.y[idx], "degree": self.degree[idx]}


def step_collate_fn(batch):
    lens = [len(item["x"]) for item in batch]
    max_len = max(lens)
    emb_dim = batch[0]["x"].shape[-1]

    x_padded = torch.zeros(len(batch), max_len, emb_dim, dtype=torch.float32)
    t_padded = torch.zeros(len(batch), max_len, dtype=torch.float32)
    y = torch.zeros(len(batch), dtype=torch.long)
    degree = torch.zeros(len(batch), dtype=torch.long)
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)

    for i, item in enumerate(batch):
        seq_len = lens[i]
        x_tensor = item["x"] if isinstance(item["x"], torch.Tensor) else torch.tensor(item["x"], dtype=torch.float32)
        x_padded[i, :seq_len] = x_tensor[:seq_len]
        t_list = item["t"]
        if isinstance(t_list, torch.Tensor):
            t_padded[i, :seq_len] = t_list[:seq_len].float()
        else:
            t_padded[i, :seq_len] = torch.tensor(t_list[:seq_len], dtype=torch.float32)
        y[i] = item["y"]
        degree[i] = int(item["degree"])
        mask[i, :seq_len] = True

    return {"x": x_padded, "t": t_padded, "y": y, "degree": degree, "mask": mask}


def prepare_step_data(pairs, embedding_model, label_to_idx, has_dates=False, batch_size=1024 * 2):
    """Prepare sequential data (embeddings, time deltas, targets, degree) for STEP."""
    x_sequences, time_spans, target_indices, degree_flags = [], [], [], []
    texts_batch, meta_batch = [], []

    for i, pair in enumerate(pairs):
        segments = split_career_to_sequence(pair[0])
        target_idx = label_to_idx.get(pair[1], 0)

        if has_dates and len(pair) >= 4:
            dates = [st if st != "-" else et for st, et in zip(pair[2], pair[3])]
            delta_t = [(t2 - t1).days / 365.0 for t1, t2 in zip(dates[:-1], dates[1:])] if len(dates) > 1 else [1.0]
        else:
            delta_t = [1.0] * max(1, len(segments) - 1)

        while len(delta_t) < len(segments):
            delta_t.append(1.0)
        delta_t = delta_t[:len(segments)]

        deg = int(pair[4]) if (has_dates and len(pair) >= 5 and pair[4] is not None) else 0

        texts_batch.append(segments)
        meta_batch.append({"target": target_idx, "t": delta_t, "degree": deg})

        if len(texts_batch) == batch_size or i == len(pairs) - 1:
            flat = [t for seg_list in texts_batch for t in seg_list]
            if flat:
                encoded = embedding_model.encode(flat, convert_to_tensor=True, show_progress_bar=False)
                idx = 0
                for j, seg_list in enumerate(texts_batch):
                    x = encoded[idx:idx + len(seg_list)].cpu()
                    idx += len(seg_list)
                    x_sequences.append(x)
                    time_spans.append(meta_batch[j]["t"])
                    target_indices.append(meta_batch[j]["target"])
                    degree_flags.append(meta_batch[j]["degree"])
            texts_batch, meta_batch = [], []

    return x_sequences, time_spans, target_indices, degree_flags


# ──────────────────────────────────────────────────────────
# Training and evaluation
# ──────────────────────────────────────────────────────────

def train_step(embedding_model, train_pairs, val_pairs, label_to_idx, num_classes,
               esco_embeddings, has_dates=False, hidden_size=64, dropout=0.1,
               lr=0.001, weight_decay=1e-4, batch_size=64, epochs=10, label_smoothing=0.1,
               clamp_max=20.0, patience=2):
    """Train STEP with cross-entropy over temperature-scaled similarity logits.

    Early stopping on validation R@10 (patience-based), aligned with the MLP/BiLSTM baselines.
    """
    print("  Preparing train sequences...")
    train_x, train_t, train_y, train_deg = prepare_step_data(
        train_pairs, embedding_model, label_to_idx, has_dates)
    print("  Preparing val sequences...")
    val_x, val_t, val_y, val_deg = prepare_step_data(
        val_pairs, embedding_model, label_to_idx, has_dates)

    train_loader = DataLoader(
        StepSequenceDataset(train_x, train_t, train_y, train_deg),
        batch_size=batch_size, shuffle=True, collate_fn=step_collate_fn,
        **_dl_kw(),
    )
    val_loader = DataLoader(
        StepSequenceDataset(val_x, val_t, val_y, val_deg),
        batch_size=batch_size, shuffle=False, collate_fn=step_collate_fn,
        **_dl_kw(),
    )

    model = STEP(
        input_size=768, hidden_size=hidden_size, output_size=768, dropout=dropout,
        num_degree_classes=NUM_DEGREE_CLASSES, degree_embed_dim=16, clamp_max=clamp_max,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    best_val_r10 = 0.0
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, n_train = 0.0, 0
        for batch in train_loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            t = batch["t"].to(device)
            m = batch["mask"].to(device)
            d = batch["degree"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=_AMP_DTYPE, enabled=device.type == "cuda"):
                outputs = model(x, timespans=t, mask=m, degree=d)
                logits = model.compute_similarity_logits(outputs, esco_embeddings)
                loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * x.size(0)
            n_train += x.size(0)
        train_loss /= n_train

        model.eval()
        val_correct_10, n_val = 0, 0
        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=_AMP_DTYPE, enabled=device.type == "cuda"):
                for batch in val_loader:
                    x = batch["x"].to(device)
                    y = batch["y"].to(device)
                    t = batch["t"].to(device)
                    m = batch["mask"].to(device)
                    d = batch["degree"].to(device)
                    outputs = model(x, timespans=t, mask=m, degree=d)
                    logits = model.compute_similarity_logits(outputs, esco_embeddings)
                    _, top10 = logits.topk(10, dim=1)
                    val_correct_10 += (top10 == y.unsqueeze(1)).any(dim=1).sum().item()
                    n_val += x.size(0)
        val_r10 = val_correct_10 / n_val

        scheduler.step()
        print(f"    Epoch {epoch:2d}/{epochs} | Train: {train_loss:.4f} | Val R@10: {val_r10:.4f}")

        if val_r10 > best_val_r10:
            best_val_r10 = val_r10
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"    Early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model.cpu()


def run_step(dataset_cache, datasets_config, results, output_path=None):
    """Train and evaluate STEP for all datasets."""
    print("\n" + "=" * 60)
    print("STEP")
    print("=" * 60)

    for ds_name, cache in dataset_cache.items():
        if (ds_name, "STEP") in results:
            print(f"  [{ds_name}] Skipping `STEP` – results already exist.")
            continue
        has_dates = datasets_config[ds_name]["dates"]
        has_degree = datasets_config[ds_name]["degree"]
        mode = "FULL (dates + degree)" if (has_dates and has_degree) else "REDUCED (uniform time, degree=0)"
        print(f"\n  [{ds_name}] Mode: {mode}")

        st_model = cache["model"]
        train_pairs = cache["train_pairs"]
        val_pairs = cache["val_pairs"]
        test_pairs = cache["test_pairs"]
        labels = cache["data"].labels

        esco = get_esco_cache(ds_name, st_model, labels)
        esco_embs_dev = esco["esco_embs"].to(device)

        model = train_step(
            st_model, train_pairs, val_pairs, esco["label_to_idx"],
            esco["num_classes"], esco_embs_dev, has_dates=has_dates,
            batch_size=get_train_batch_size(ds_name),
            epochs=get_train_epochs(ds_name),
            patience=get_train_patience(ds_name),
        )
        cpr_dir = get_cpr_models_dir()
        os.makedirs(cpr_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(cpr_dir, f"{ds_name}_STEP.pt"))

        # Evaluate
        print("  Evaluating on test set...")
        test_x, test_t, test_y, test_deg = prepare_step_data(
            test_pairs, st_model, esco["label_to_idx"], has_dates)
        test_loader = DataLoader(
            StepSequenceDataset(test_x, test_t, test_y, test_deg),
            batch_size=1024 * 2, shuffle=False, collate_fn=step_collate_fn,
            **_dl_kw(),
        )

        model = model.to(device)
        model.eval()
        all_predicted = []
        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=_AMP_DTYPE, enabled=device.type == "cuda"):
                for batch in test_loader:
                    x = batch["x"].to(device)
                    t = batch["t"].to(device)
                    m = batch["mask"].to(device)
                    d = batch["degree"].to(device)
                    outputs = model(x, timespans=t, mask=m, degree=d)
                    logits = model.compute_similarity_logits(outputs, esco_embs_dev)
                    _, top_indices = logits.topk(10, dim=1)
                    for row in top_indices:
                        all_predicted.append([esco["idx_to_label"].get(idx.item(), "") for idx in row])

        test_career, test_gt = extract_pairs_texts(test_pairs)
        scores = evaluate_many_to_one(all_predicted, test_gt, input_career_texts=test_career)
        results[(ds_name, "STEP")] = scores
        save_incremental_results(results, output_path)
        print(f"  MRR={scores['MRR']:.4f}  R@5={scores['R@5']:.4f}  R@10={scores['R@10']:.4f}"
              + (f"  Div@10={scores['Diversity@10']:.4f}" if "Diversity@10" in scores else "")
              + (f"  Novelty={scores['Novelty']:.4f}" if "Novelty" in scores else ""))

        del model
        torch.cuda.empty_cache()
