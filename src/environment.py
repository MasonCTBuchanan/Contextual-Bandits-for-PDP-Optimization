import numpy as np


class PDPEnvironment:
    """
    Hidden environment that simulates whether a visitor buys or not.

    The policies do not know the true weights inside this environment.
    They only observe context, choose an arm, receive a reward, and learn.
    """

    def __init__(self, config, feature_names, seed=42):
        self.config = config
        self.feature_names = feature_names
        self.arm_names = config.arm_names

        # This RNG controls purchase/no-purchase randomness
        self.reward_rng = np.random.default_rng(seed)

        # This RNG controls the hidden randomized environment weights
        # It stays the same across all policies.
        self.weight_rng = np.random.default_rng(config.environment_seed)

        self.n_arms = len(config.arm_names)
        self.n_features = len(feature_names)

        self.true_weights = self._build_true_weights()

    def _idx(self, feature_name):
        return self.feature_names.index(feature_name)

    def _build_true_weights(self):
        """
        Builds randomized hidden true weights for each PDP arm.

        All non-intercept weights are randomly sampled from the configured range.
        Intercepts stay fixed and negative so base conversion rates are not too high.
        """
        weights = self.weight_rng.uniform(
            low=self.config.random_weight_low,
            high=self.config.random_weight_high,
            size=(self.n_arms, self.n_features),
        )

        # Keep intercepts fixed
        for arm in range(self.n_arms):
            weights[arm, self._idx("intercept")] = self.config.arm_intercepts[arm]

        return weights

    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-x))

    def get_purchase_probability(self, context_vector, arm):
        """
        Returns the hidden true probability of purchase for a visitor and arm.
        """
        logit = context_vector @ self.true_weights[arm]
        probability = self._sigmoid(logit)
        return probability

    def get_reward(self, context_vector, arm):
        """
        Returns binary reward.

        1 = bought
        0 = did not buy
        """
        probability = self.get_purchase_probability(context_vector, arm)
        reward = self.reward_rng.binomial(1, probability)

        return reward, probability