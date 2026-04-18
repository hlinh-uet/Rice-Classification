from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainConfig:
    dataset_dir: Path
    output_dir: Path = Path("artifacts")
    concepts_path: Path = Path("configs/concepts.json")
    model_name: str = "openai/clip-vit-base-patch32"
    prompt_template: str = "a macro photo of a {} rice grain"
    batch_size: int = 64
    epochs: int = 50
    learning_rate: float = 1e-5
    knn_neighbors: int = 30
    clean_consensus_threshold: float = 0.9
    estimated_noise_rate: float = 0.28
    num_gradual: int = 10
    random_seed: int = 42
