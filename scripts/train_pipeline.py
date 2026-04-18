import argparse
from pathlib import Path

import torch

from rice_classification.core.config import TrainConfig
from rice_classification.core.runtime import resolve_device, set_seed
from rice_classification.data.indexing import build_dataset_index
from rice_classification.pipelines.labeling_pipeline import generate_weak_labels, split_clean_noisy
from rice_classification.pipelines.training_pipeline import evaluate_ensemble, train_asymmetric_coteaching


def parse_args():
    parser = argparse.ArgumentParser(description="Rice classification pipeline for local training")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Path to Rice_Image_Dataset")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"), help="Output directory")
    parser.add_argument(
        "--concepts-file",
        type=Path,
        default=Path("configs/concepts.json"),
        help="Path to concepts JSON file",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--knn-neighbors", type=int, default=30)
    parser.add_argument("--consensus-threshold", type=float, default=0.9)
    parser.add_argument("--noise-rate", type=float, default=0.28)
    parser.add_argument("--num-gradual", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def run_training(config):
    config.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config.random_seed)
    device = resolve_device()
    print(f"Using device: {device}")

    df = build_dataset_index(config.dataset_dir, config.random_seed)
    print(f"Indexed {len(df)} samples")

    df, embeddings = generate_weak_labels(df, config, device)
    df, clean_df, noisy_df = split_clean_noisy(
        df, embeddings, config.knn_neighbors, config.clean_consensus_threshold
    )
    print(f"Clean samples: {len(clean_df)} | Noisy samples: {len(noisy_df)}")

    noisy_df[["image_path", "weak_label"]].to_csv(config.output_dir / "noisy_samples.csv", index=False)
    model1, model2, eval_loader = train_asymmetric_coteaching(df, config, device)
    final_labels, report = evaluate_ensemble(model1, model2, eval_loader, df["true_label"].values, device)

    print("\nFinal pseudo-label report:")
    print(report)
    df["final_label"] = final_labels
    df.to_csv(config.output_dir / "labeled_dataset.csv", index=False)

    torch.save(model1.state_dict(), config.output_dir / "mobilenet_act_rice.pth")
    torch.save(model2.state_dict(), config.output_dir / "resnet18_act_rice.pth")
    print(f"Saved outputs to {config.output_dir.resolve()}")


def main():
    args = parse_args()
    config = TrainConfig(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        concepts_path=args.concepts_file,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        knn_neighbors=args.knn_neighbors,
        clean_consensus_threshold=args.consensus_threshold,
        estimated_noise_rate=args.noise_rate,
        num_gradual=args.num_gradual,
        random_seed=args.seed,
    )
    run_training(config)


if __name__ == "__main__":
    main()
