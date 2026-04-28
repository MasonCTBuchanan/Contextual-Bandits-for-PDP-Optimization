import matplotlib.pyplot as plt
import pandas as pd


def save_summary_tables(results_df, config):
    """
    Saves final results and arm selection counts.
    """
    config.output_dir.mkdir(exist_ok=True)

    summary_df = (
        results_df.groupby("policy")
        .agg(
            total_purchases=("reward", "sum"),
            conversion_rate=("reward", "mean"),
            avg_true_purchase_probability=("true_purchase_probability", "mean"),
        )
        .reset_index()
        .sort_values(by="total_purchases", ascending=False)
    )

    arm_counts_df = (
        results_df.groupby(["policy", "arm_name"])
        .size()
        .reset_index(name="times_selected")
    )

    summary_df.to_csv(config.output_dir / "final_results.csv", index=False)
    arm_counts_df.to_csv(config.output_dir / "arm_selection_counts.csv", index=False)
    results_df.to_csv(config.output_dir / "full_simulation_results.csv", index=False)

    return summary_df, arm_counts_df


def plot_cumulative_rewards(results_df, config):
    """
    Plots cumulative purchases over time.
    """
    config.output_dir.mkdir(exist_ok=True)

    plt.figure(figsize=(10, 6))

    for policy_name, group in results_df.groupby("policy"):
        plt.plot(
            group["step"],
            group["cumulative_reward"],
            label=policy_name,
        )

    plt.title("Cumulative Purchases Over Time")
    plt.xlabel("Visitor Number")
    plt.ylabel("Cumulative Purchases")
    plt.legend()
    plt.tight_layout()
    plt.savefig(config.output_dir / "cumulative_rewards.png", dpi=300)
    plt.close()


def plot_conversion_rates(results_df, config):
    """
    Plots running conversion rate over time.
    """
    config.output_dir.mkdir(exist_ok=True)

    plt.figure(figsize=(10, 6))

    for policy_name, group in results_df.groupby("policy"):
        plt.plot(
            group["step"],
            group["conversion_rate_so_far"],
            label=policy_name,
        )

    plt.title("Running Conversion Rate Over Time")
    plt.xlabel("Visitor Number")
    plt.ylabel("Conversion Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(config.output_dir / "conversion_rates.png", dpi=300)
    plt.close()


def plot_arm_selection_counts(results_df, config):
    """
    Plots how often each policy selected each PDP arm.
    """
    config.output_dir.mkdir(exist_ok=True)

    arm_counts = (
        results_df.groupby(["policy", "arm_name"])
        .size()
        .reset_index(name="times_selected")
    )

    pivot_df = arm_counts.pivot(
        index="policy",
        columns="arm_name",
        values="times_selected",
    ).fillna(0)

    pivot_df.plot(kind="bar", figsize=(10, 6))

    plt.title("PDP Arm Selection Counts by Policy")
    plt.xlabel("Policy")
    plt.ylabel("Times Selected")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(config.output_dir / "arm_selection_counts.png", dpi=300)
    plt.close()