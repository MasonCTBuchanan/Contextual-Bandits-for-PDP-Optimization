from src.config import Config
from src.data_simulation import generate_visitors, encode_contexts
from src.simulation import run_experiment
from src.visualization import (
    save_summary_tables,
    plot_cumulative_rewards,
    plot_conversion_rates,
    plot_arm_selection_counts,
)


def main():
    config = Config()

    print("Generating synthetic visitors...")
    visitors_df = generate_visitors(config)

    print("Encoding visitor context features...")
    X, feature_names, encoded_df = encode_contexts(visitors_df, config)

    print("Running bandit simulations...")
    results_df = run_experiment(config, X, feature_names)

    print("Saving summary tables...")
    summary_df, arm_counts_df = save_summary_tables(results_df, config)

    print("Creating plots...")
    plot_cumulative_rewards(results_df, config)
    plot_conversion_rates(results_df, config)
    plot_arm_selection_counts(results_df, config)

    print("\nFinal Results:")
    print(summary_df)

    print("\nArm Selection Counts:")
    print(arm_counts_df)

    print("\nDone. Check the outputs/ folder for plots and CSV files.")


if __name__ == "__main__":
    main()