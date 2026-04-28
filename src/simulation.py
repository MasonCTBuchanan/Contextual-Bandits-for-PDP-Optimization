import pandas as pd

from src.environment import PDPEnvironment
from src.policies import (
    RandomPolicy,
    EpsilonGreedyPolicy,
    ThompsonSamplingPolicy,
)


def run_single_policy(config, X, feature_names, policy, policy_name, seed_offset=0):
    """
    Runs one policy through all visitors.
    """
    env = PDPEnvironment(
        config=config,
        feature_names=feature_names,
        seed=config.random_seed + seed_offset,
    )

    records = []
    cumulative_reward = 0

    for i in range(len(X)):
        context_vector = X[i]

        arm = policy.select_arm(context_vector)

        reward, true_probability = env.get_reward(context_vector, arm)

        policy.update(context_vector, arm, reward)

        cumulative_reward += reward
        conversion_rate_so_far = cumulative_reward / (i + 1)

        records.append(
            {
                "step": i + 1,
                "policy": policy_name,
                "arm": arm,
                "arm_name": config.arm_names[arm],
                "reward": reward,
                "true_purchase_probability": true_probability,
                "cumulative_reward": cumulative_reward,
                "conversion_rate_so_far": conversion_rate_so_far,
            }
        )

    return pd.DataFrame(records)


def run_experiment(config, X, feature_names):
    """
    Runs all policies and combines the results.
    """
    n_arms = len(config.arm_names)
    n_features = X.shape[1]

    policies = [
        (
            "Random Policy",
            RandomPolicy(
                n_arms=n_arms,
                seed=config.random_seed + 10,
            ),
        ),
        (
            "Epsilon-Greedy Policy",
            EpsilonGreedyPolicy(
                n_arms=n_arms,
                epsilon=config.epsilon,
                seed=config.random_seed + 20,
            ),
        ),
        (
            "Thompson Sampling Policy",
            ThompsonSamplingPolicy(
                n_arms=n_arms,
                n_features=n_features,
                alpha=config.thompson_alpha,
                lambda_prior=config.thompson_lambda,
                seed=config.random_seed + 30,
            ),
        ),
    ]

    all_results = []

    for index, (policy_name, policy) in enumerate(policies):
        results = run_single_policy(
            config=config,
            X=X,
            feature_names=feature_names,
            policy=policy,
            policy_name=policy_name,
            seed_offset=100 + index,
        )

        all_results.append(results)

    return pd.concat(all_results, ignore_index=True)