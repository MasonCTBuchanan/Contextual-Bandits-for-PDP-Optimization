from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    random_seed: int = 42

    # Number of synthetic visitors in the simulation
    n_visitors: int = 5000

    # PDP arms
    arm_names: tuple = (
        "Standard PDP",
        "Trust-heavy PDP",
        "Discount-offer PDP",
    )

    # Epsilon-greedy exploration rate
    epsilon: float = 0.10

    # Thompson Sampling settings
    thompson_alpha: float = 0.50
    thompson_lambda: float = 1.00

    # Output folder
    output_dir: Path = Path("outputs")