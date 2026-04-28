from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    random_seed: int = 42

    # Separate seed for the hidden environment weights
    environment_seed: int = 1234
    # Number of synthetic visitors in the simulation
    n_visitors: int = 2500    # PDP arms
    arm_names: tuple = (
        "Standard PDP",
        "Trust-heavy PDP",
        "Discount-offer PDP",
    )

    # Epsilon-greedy exploration rate
    epsilon: float = 0.10

    # Random environment weight settings
    random_weight_low: float = -1.0
    random_weight_high: float = 1.0

    # Keep intercepts fixed so base conversion rates stay reasonable
    arm_intercepts: tuple = (
        -2.20,  # Standard PDP
        -2.35,  # Trust-heavy PDP
        -2.30,  # Discount-offer PDP
    )

    # Thompson Sampling settings
    thompson_alpha: float = 0.50
    thompson_lambda: float = 1.00

    # Output folder
    output_dir: Path = Path("outputs")