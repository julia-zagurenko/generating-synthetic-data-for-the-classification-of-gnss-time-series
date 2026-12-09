"""Reproduce the GNSS Attention-GAN experiments described in the ISPRS paper."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.utils import check_random_state
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent
LABEL_COLUMN = "label"
IDENTIFIER_COLUMNS = {"GPS_Time(s)", "PRN", "index"}
FEATURE_COLUMNS = ["Elevation", "Azimuth", "CNR", "Pr_Residual", "Pr_residual_Root_of_sum_of_square_error", "Pr_Residual_cigma"]
EXPECTED_FEATURE_COUNT = 6
PAPER_RESULTS = {
    "baseline": {
        "SVM": (0.67, (0.67, 0.67), (0.00, 0.10), (0.00, 0.80)),
        "RF": (0.74, (0.97, 0.73), (0.22, 0.10), (0.36, 0.84)),
        "LR": (0.73, (0.97, 0.72), (0.20, 0.10), (0.33, 0.84)),
        "GB": (0.75, (0.93, 0.73), (0.26, 0.99), (0.40, 0.84)),
    },
    "augmented": {
        "SVM": (0.71, (0.61, 0.73), (0.29, 0.91), (0.39, 0.81)),
        "RF": (0.76, (0.69, 0.77), (0.46, 0.90), (0.55, 0.83)),
        "LR": (0.72, (0.70, 0.73), (0.27, 0.94), (0.39, 0.82)),
        "GB": (0.73, (0.67, 0.74), (0.35, 0.92), (0.46, 0.82)),
    },
}


class TransformerAutoencoder(nn.Module):
    """Attention encoder with a reconstruction head for scalar features."""

    def __init__(
        self, feature_count: int, latent_dim: int, heads: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(1, latent_dim)
        self.feature_embedding = nn.Parameter(torch.empty(1, feature_count, latent_dim))
        nn.init.normal_(self.feature_embedding, std=0.02)
        self.attention = nn.MultiheadAttention(
            latent_dim, heads, dropout=dropout, batch_first=True
        )
        self.attention_norm = nn.LayerNorm(latent_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim * 2, latent_dim),
        )
        self.output_norm = nn.LayerNorm(latent_dim)
        self.reconstruction = nn.Linear(latent_dim, feature_count)

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        tokens = self.input_projection(features.unsqueeze(-1)) + self.feature_embedding
        attended, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        tokens = self.attention_norm(tokens + attended)
        tokens = self.output_norm(tokens + self.feed_forward(tokens))
        return tokens.mean(dim=1)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encode(features)
        return self.reconstruction(latent), latent


class AttentionGenerator(nn.Module):
    def __init__(self, feature_count: int, width: int = 256, heads: int = 4) -> None:
        super().__init__()
        self.feature_count = feature_count
        self.input_layers = nn.Sequential(
            nn.Linear(feature_count, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, feature_count * width),
            nn.ReLU(),
        )
        self.position_embedding = nn.Parameter(torch.empty(1, feature_count, width))
        nn.init.normal_(self.position_embedding, std=0.02)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.attention_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, width * 2), nn.ReLU(), nn.Linear(width * 2, width)
        )
        self.output_norm = nn.LayerNorm(width)
        self.output_projection = nn.Linear(width, 1)

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        tokens = self.input_layers(noise).reshape(
            noise.shape[0], self.feature_count, -1
        )
        tokens = tokens + self.position_embedding
        attended, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        tokens = self.attention_norm(tokens + attended)
        tokens = self.output_norm(tokens + self.feed_forward(tokens))
        return self.output_projection(tokens).squeeze(-1)


class AttentionCritic(nn.Module):
    def __init__(self, feature_count: int, width: int = 64, heads: int = 4) -> None:
        super().__init__()
        self.input_projection = nn.Linear(1, 256)
        self.feature_layers = nn.Sequential(
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, width),
            nn.LeakyReLU(0.2),
        )
        self.position_embedding = nn.Parameter(torch.empty(1, feature_count, width))
        nn.init.normal_(self.position_embedding, std=0.02)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.attention_norm = nn.LayerNorm(width)
        self.output_projection = nn.Linear(width, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        tokens = self.feature_layers(self.input_projection(features.unsqueeze(-1)))
        tokens = tokens + self.position_embedding
        attended, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        tokens = self.attention_norm(tokens + attended)
        return self.output_projection(tokens.mean(dim=1)).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the transformer encoder, Attention-WGAN-GP and classifiers."
    )
    parser.add_argument("--train-path", type=Path, default=ROOT / "GNSS_train.xlsx")
    parser.add_argument("--test-path", type=Path, default=ROOT / "GNSS_test.xlsx")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "attention_gan_outputs",
        help="Root output directory; each training scope gets its own subdirectory.",
    )
    parser.add_argument(
        "--training-scope",
        choices=("full-train", "fixed-subset"),
        default="full-train",
        help=(
            "full-train fits preprocessing, encoder and GAN on the training "
            "split; fixed-subset fits every stage on the selected 2,000 LOS "
            "and 200 NLOS examples."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("baseline", "full"),
        default="full",
        help="baseline trains only the encoder/classifiers; full also trains the GAN.",
    )
    parser.add_argument(
        "--nlos-label",
        type=int,
        choices=(0, 1),
        default=0,
        help="Label value treated as NLOS. The supplied workbook suggests 0.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--holdout-size", type=float, default=0.2)
    parser.add_argument("--encoder-epochs", type=int, default=100)
    parser.add_argument("--gan-steps", type=int, default=5000)
    parser.add_argument("--critic-steps", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--encoder-heads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--gan-learning-rate", type=float, default=1e-4)
    parser.add_argument("--gradient-penalty", type=float, default=10.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--predict-unlabeled-test",
        action="store_true",
        help="Write predictions for GNSS_test.xlsx; no test metrics are possible.",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Validate the workbook schema and print row/class counts without training.",
    )
    args = parser.parse_args()
    if not 0 < args.holdout_size < 1:
        parser.error("--holdout-size must be between 0 and 1")
    for name in ("encoder_epochs", "gan_steps", "critic_steps", "batch_size"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.latent_dim % args.encoder_heads:
        parser.error("--latent-dim must be divisible by --encoder-heads")
    if args.mode == "full" and args.latent_dim < 2:
        parser.error("--latent-dim must be at least 2")
    return args


def load_training_data(
    path: Path,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Training workbook not found: {path}")
    frame = pd.read_excel(path)
    frame.columns = frame.columns.astype(str).str.strip()
    if LABEL_COLUMN not in frame.columns:
        raise ValueError(f"{path.name} is missing required column: {LABEL_COLUMN}")
    
    forbidden = {LABEL_COLUMN} | IDENTIFIER_COLUMNS
    leak_features = set(FEATURE_COLUMNS) & forbidden
    if leak_features:
        raise ValueError(f"Feature list contains forbidden columns: {leak_features}")

    feature_names = FEATURE_COLUMNS.copy()

    if len(feature_names) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"{path.name} must contain {EXPECTED_FEATURE_COUNT} feature columns "
            f"after excluding the label, identifiers and leakage columns; found {len(feature_names)}: "
            f"{feature_names}"
        )
    numeric = frame.loc[:, feature_names].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Training features contain missing or non-finite values.")
    labels = pd.to_numeric(frame[LABEL_COLUMN], errors="coerce")
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError("The training label must contain only binary values 0 and 1.")
    return numeric, labels.to_numpy(dtype=np.int64), feature_names


def load_unlabeled_test(path: Path, feature_names: list[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Test workbook not found: {path}")
    frame = pd.read_excel(path)
    frame.columns = frame.columns.astype(str).str.strip()
    missing = [column for column in feature_names if column not in frame.columns]
    if missing:
        raise ValueError(
            f"{path.name} cannot be used for predictions because it is missing "
            f"the 16 training feature columns: {missing}"
        )
    numeric = frame.loc[:, feature_names].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Test features contain missing or non-finite values.")
    return numeric


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but it is not available.")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def train_encoder(
    values: np.ndarray,
    feature_count: int,
    args: argparse.Namespace,
    device: torch.device,
) -> TransformerAutoencoder:
    model = TransformerAutoencoder(
        feature_count=feature_count,
        latent_dim=args.latent_dim,
        heads=args.encoder_heads,
    ).to(device)
    dataset = TensorDataset(torch.as_tensor(values, dtype=torch.float32))
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=False
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_function = nn.MSELoss()
    for epoch in range(args.encoder_epochs):
        model.train()
        total_loss = 0.0
        count = 0
        for (batch,) in loader:
            batch = batch.to(device)
            reconstruction, _ = model(batch)
            loss = loss_function(reconstruction, batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
            count += len(batch)
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == args.encoder_epochs:
            print(f"Encoder epoch {epoch + 1}/{args.encoder_epochs}: MSE={total_loss / count:.6f}")
    return model


def encode(model: TransformerAutoencoder, values: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    tensors = torch.as_tensor(values, dtype=torch.float32)
    batches: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in DataLoader(tensors, batch_size=4096, shuffle=False):
            latent = model.encode(batch.to(device))
            batches.append(latent.cpu().numpy())
    return np.concatenate(batches, axis=0)


def gradient_penalty(
    critic: AttentionCritic, real: torch.Tensor, fake: torch.Tensor
) -> torch.Tensor:
    alpha = torch.rand(real.size(0), 1, device=real.device)
    interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    scores = critic(interpolated)
    gradients = torch.autograd.grad(
        outputs=scores,
        inputs=interpolated,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    return (gradients.norm(2, dim=1) - 1).square().mean()


def train_attention_gan(
    real_values: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> AttentionGenerator:
    if len(real_values) < 2:
        raise ValueError("At least two real NLOS samples are required to train the GAN.")
    feature_count = real_values.shape[1]
    generator = AttentionGenerator(feature_count).to(device)
    critic = AttentionCritic(feature_count).to(device)
    generator_optimizer = torch.optim.Adam(
        generator.parameters(), lr=args.gan_learning_rate, betas=(0.0, 0.9)
    )
    critic_optimizer = torch.optim.Adam(
        critic.parameters(), lr=args.gan_learning_rate, betas=(0.0, 0.9)
    )
    real_tensor = torch.as_tensor(real_values, dtype=torch.float32, device=device)

    for step in range(args.gan_steps):
        critic_loss_value = 0.0
        for _ in range(args.critic_steps):
            indices = torch.randint(len(real_tensor), (args.batch_size,), device=device)
            real = real_tensor[indices]
            fake = generator(torch.randn_like(real)).detach()
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                loss = (
                    critic(fake).mean()
                    - critic(real).mean()
                    + args.gradient_penalty * gradient_penalty(critic, real, fake)
                )
                critic_optimizer.zero_grad(set_to_none=True)
                loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), max_norm=1.0)
            critic_optimizer.step()
            critic_loss_value += loss.item()

        generated = generator(
            torch.randn(args.batch_size, feature_count, device=device)
        )
        generator_loss = -critic(generated).mean()
        generator_optimizer.zero_grad(set_to_none=True)
        generator_loss.backward()
        generator_optimizer.step()

        if step == 0 or (step + 1) % 250 == 0 or step + 1 == args.gan_steps:
            print(
                f"GAN step {step + 1}/{args.gan_steps}: "
                f"critic={critic_loss_value / args.critic_steps:.5f}, "
                f"generator={generator_loss.item():.5f}"
            )
    generator.eval()
    return generator


def generate_samples(
    generator: AttentionGenerator,
    count: int,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    samples: list[np.ndarray] = []
    feature_count = generator.position_embedding.shape[1]
    with torch.inference_mode():
        for start in range(0, count, batch_size):
            size = min(batch_size, count - start)
            noise = torch.randn(size, feature_count, device=device)
            samples.append(generator(noise).cpu().numpy())
    return np.concatenate(samples, axis=0)


def build_classifiers(seed: int) -> dict[str, Any]:
    return {
        "SVM": SVC(kernel="rbf", C=1.0, gamma="scale"),
        "RF": RandomForestClassifier(
            n_estimators=200, random_state=seed, n_jobs=-1
        ),
        "LR": LogisticRegression(max_iter=2000, random_state=seed),
        "GB": GradientBoostingClassifier(random_state=seed),
    }


def calculate_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, nlos_label: int
) -> dict[str, float]:
    los_label = 1 - nlos_label
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[nlos_label, los_label],
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_nlos": float(precision[0]),
        "precision_los": float(precision[1]),
        "recall_nlos": float(recall[0]),
        "recall_los": float(recall[1]),
        "f1_nlos": float(f1[0]),
        "f1_los": float(f1[1]),
    }


def write_comparison(
    results: list[dict[str, Any]], output_dir: Path
) -> None:
    local = {(row["setup"], row["model"]): row for row in results}
    fields = (
        ("accuracy", 0),
        ("precision_nlos", 1),
        ("precision_los", 1),
        ("recall_nlos", 2),
        ("recall_los", 2),
        ("f1_nlos", 3),
        ("f1_los", 3),
    )
    rows = []
    for setup, models in PAPER_RESULTS.items():
        for model, paper_values in models.items():
            row: dict[str, Any] = {"setup": setup, "model": model}
            local_values = local.get((setup, model))
            for name, paper_index in fields:
                if name == "accuracy":
                    row[f"paper_{name}"] = paper_values[paper_index]
                else:
                    class_index = 0 if name.endswith("_nlos") else 1
                    row[f"paper_{name}"] = paper_values[paper_index][class_index]
                row[f"local_{name}"] = (
                    local_values[name] if local_values is not None else np.nan
                )
            rows.append(row)
    pd.DataFrame(rows).to_csv(
        output_dir / "paper_vs_local.csv", index=False, float_format="%.4f"
    )


def run(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    features, labels, feature_names = load_training_data(args.train_path)
    counts = pd.Series(labels).value_counts().sort_index().to_dict()
    print(f"Training workbook: {args.train_path}")
    print(f"Rows: {len(features):,}; class counts: {counts}")
    print(f"Feature columns ({len(feature_names)}): {', '.join(feature_names)}")
    if args.inspect_only:
        if args.test_path.is_file():
            print(
                f"Unlabeled test workbook rows: "
                f"{len(pd.read_excel(args.test_path)):,}"
            )
        return

    device = select_device(args.device)
    print(f"Training device: {device}")
    indices = np.arange(len(labels))
    train_indices, holdout_indices = train_test_split(
        indices,
        test_size=args.holdout_size,
        random_state=args.seed,
        stratify=labels,
    )
    nlos_label = args.nlos_label
    los_label = 1 - nlos_label
    train_labels = labels[train_indices]
    if (train_labels == nlos_label).sum() < 200:
        raise ValueError("Training split has fewer than 200 NLOS examples.")
    if (train_labels == los_label).sum() < 2000:
        raise ValueError("Training split has fewer than 2,000 LOS examples.")

    rng = check_random_state(args.seed)
    selected_nlos = rng.choice(
        np.flatnonzero(train_labels == nlos_label), size=200, replace=False
    )
    selected_los = rng.choice(
        np.flatnonzero(train_labels == los_label), size=2000, replace=False
    )
    selected = np.concatenate((selected_los, selected_nlos))

    if args.training_scope == "full-train":
        preprocessing_positions = np.arange(len(train_indices))
    else:
        preprocessing_positions = selected
    preprocessing_indices = train_indices[preprocessing_positions]
    preprocessing_labels = train_labels[preprocessing_positions]

    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(features.iloc[preprocessing_indices])
    holdout_scaled = scaler.transform(features.iloc[holdout_indices])
    encoder = train_encoder(train_scaled, len(feature_names), args, device)
    preprocessing_encoded = encode(encoder, train_scaled, device)
    holdout_encoded = encode(encoder, holdout_scaled, device)
    output_dir = args.output_dir / args.training_scope
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": encoder.state_dict(),
            "feature_names": feature_names,
            "latent_dim": args.latent_dim,
            "encoder_heads": args.encoder_heads,
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
        },
        output_dir / "transformer_encoder.pt",
    )

    if args.training_scope == "full-train":
        baseline_x = preprocessing_encoded[selected]
    else:
        baseline_x = preprocessing_encoded
    baseline_y = train_labels[selected]
    holdout_y = labels[holdout_indices]
    results: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}

    def evaluate_setup(
        setup: str, train_x: np.ndarray, train_y: np.ndarray
    ) -> None:
        for name, model in build_classifiers(args.seed).items():
            model.fit(train_x, train_y)
            predictions = model.predict(holdout_encoded)
            row = {
                "setup": setup,
                "model": name,
                "n_train_los": int((train_y == los_label).sum()),
                "n_train_nlos": int((train_y == nlos_label).sum()),
                **calculate_metrics(holdout_y, predictions, nlos_label),
            }
            results.append(row)
            fitted_models[f"{setup}_{name}"] = model
            print(
                f"{setup:9s} {name:3s} "
                f"accuracy={row['accuracy']:.4f} "
                f"F1(NLOS)={row['f1_nlos']:.4f} "
                f"F1(LOS)={row['f1_los']:.4f}"
            )

    evaluate_setup("baseline", baseline_x, baseline_y)

    if args.mode == "full":
        gan_training_nlos = train_scaled[preprocessing_labels == nlos_label]
        generator = train_attention_gan(gan_training_nlos, args, device)
        synthetic = generate_samples(
            generator, 800, device, args.batch_size
        )
        synthetic_encoded = encode(encoder, synthetic, device)
        torch.save(
            {
                "state_dict": generator.state_dict(),
                "feature_names": feature_names,
                "output_samples": 800,
                "nlos_label": nlos_label,
                "scaler_mean": scaler.mean_,
                "scaler_scale": scaler.scale_,
            },
            output_dir / "attention_gan_generator.pt",
        )
        augmented_x = np.concatenate((baseline_x, synthetic_encoded), axis=0)
        augmented_y = np.concatenate(
            (baseline_y, np.full(800, nlos_label, dtype=np.int64))
        )
        evaluate_setup("augmented", augmented_x, augmented_y)

    pd.DataFrame(results).to_csv(
        output_dir / "local_results.csv", index=False, float_format="%.4f"
    )
    write_comparison(results, output_dir)

    metadata = {
        "seed": args.seed,
        "mode": args.mode,
        "training_scope": args.training_scope,
        "nlos_label": nlos_label,
        "los_label": los_label,
        "train_rows": int(len(train_indices)),
        "holdout_rows": int(len(holdout_indices)),
        "preprocessing_training_rows": int(len(preprocessing_indices)),
        "gan_training_nlos_rows": int(
            (preprocessing_labels == nlos_label).sum()
        ) if args.mode == "full" else None,
        "classifier_baseline_rows": int(len(baseline_y)),
        "classifier_augmented_rows": (
            int(len(baseline_y) + 800) if args.mode == "full" else None
        ),
        "full_training_class_counts": {
            str(label): int(count) for label, count in counts.items()
        },
        "train_split_class_counts": {
            str(label): int((train_labels == label).sum()) for label in (0, 1)
        },
        "holdout_split_class_counts": {
            str(label): int((holdout_y == label).sum()) for label in (0, 1)
        },
        "features": feature_names,
        "encoder_epochs": args.encoder_epochs,
        "gan_steps": args.gan_steps if args.mode == "full" else None,
        "device": str(device),
        "test_workbook_has_labels": False,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    if args.predict_unlabeled_test:
        test_features = load_unlabeled_test(args.test_path, feature_names)
        test_encoded = encode(
            encoder, scaler.transform(test_features), device
        )
        prediction_frame = pd.DataFrame(index=test_features.index)
        prediction_frame["record_index"] = np.arange(len(test_features))
        for name, model in fitted_models.items():
            prediction_frame[f"{name}_label"] = model.predict(test_encoded)
        prediction_path = output_dir / "GNSS_test_predictions.csv"
        prediction_frame.to_csv(prediction_path, index=False)
        print(f"Unlabeled-test predictions saved to {prediction_path}")

    print(f"Run outputs: {output_dir}")
    print(f"Local metrics: {output_dir / 'local_results.csv'}")
    print(f"Paper comparison: {output_dir / 'paper_vs_local.csv'}")


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
