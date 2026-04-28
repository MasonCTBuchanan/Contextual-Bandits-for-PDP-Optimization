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
        self.rng = np.random.default_rng(seed)

        self.n_arms = len(config.arm_names)
        self.n_features = len(feature_names)

        self.true_weights = self._build_true_weights()

    def _idx(self, feature_name):
        return self.feature_names.index(feature_name)

    def _build_true_weights(self):
        """
        Builds the hidden true weights for each PDP arm.

        Arm 0: Standard PDP
        Arm 1: Trust-heavy PDP
        Arm 2: Discount-offer PDP
        """
        weights = np.zeros((self.n_arms, self.n_features))
        # Arm 0: Standard PDP
        weights[0, self._idx("intercept")] = -2.20
        weights[0, self._idx("product_popularity")] = 0.90
        weights[0, self._idx("device_desktop")] = 0.20
        weights[0, self._idx("device_mobile")] = -0.10
        weights[0, self._idx("price_high")] = -0.25
        weights[0, self._idx("traffic_organic")] = 0.20
        weights[0, self._idx("traffic_email")] = 0.15

        # Arm 1: Trust-heavy PDP
        weights[1, self._idx("intercept")] = -2.35
        weights[1, self._idx("product_popularity")] = 0.65
        weights[1, self._idx("price_high")] = 1.00
        weights[1, self._idx("price_mid")] = 0.35
        weights[1, self._idx("device_desktop")] = 0.25
        weights[1, self._idx("category_watches")] = 0.50
        weights[1, self._idx("category_rings")] = 0.35
        weights[1, self._idx("traffic_email")] = 0.25

        # Arm 2: Discount-offer PDP
        weights[2, self._idx("intercept")] = -2.30
        weights[2, self._idx("product_popularity")] = 0.55
        weights[2, self._idx("price_low")] = 0.80
        weights[2, self._idx("price_mid")] = 0.40
        weights[2, self._idx("traffic_paid_search")] = 0.60
        weights[2, self._idx("traffic_social")] = 0.60
        weights[2, self._idx("device_mobile")] = 0.25
        weights[2, self._idx("category_bracelets")] = 0.20
        weights[2, self._idx("category_necklaces")] = 0.15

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
        reward = self.rng.binomial(1, probability)

        return reward, probability