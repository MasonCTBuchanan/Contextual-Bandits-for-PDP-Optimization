import numpy as np
from sklearn.linear_model import SGDClassifier


class RandomPolicy:
    """
    Randomly chooses one of the PDP arms.
    This is our simplest baseline.
    """

    def __init__(self, n_arms, seed=42):
        self.n_arms = n_arms
        self.rng = np.random.default_rng(seed)

    def select_arm(self, context_vector):
        return self.rng.integers(0, self.n_arms)

    def update(self, context_vector, arm, reward):
        pass


class EpsilonGreedyPolicy:
    """
    Epsilon-greedy policy.

    Most of the time it chooses the arm with the best average reward so far.
    Some of the time it explores randomly.
    """

    def __init__(self, n_arms, epsilon=0.10, seed=42):
        self.n_arms = n_arms
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)

        self.counts = np.zeros(n_arms)
        self.reward_sums = np.zeros(n_arms)

    def select_arm(self, context_vector):
        # Make sure every arm gets tried at least once
        untried_arms = np.where(self.counts == 0)[0]
        if len(untried_arms) > 0:
            return self.rng.choice(untried_arms)

        # Explore
        if self.rng.random() < self.epsilon:
            return self.rng.integers(0, self.n_arms)

        # Exploit
        average_rewards = self.reward_sums / self.counts
        return int(np.argmax(average_rewards))

    def update(self, context_vector, arm, reward):
        self.counts[arm] += 1
        self.reward_sums[arm] += reward


class ThompsonSamplingPolicy:
    """
    Bootstrapped logistic Thompson Sampling.

    Each PDP arm has several online logistic regression models.
    During selection, the policy samples one model per arm and chooses the arm
    with the highest predicted purchase probability.

    This keeps the Thompson Sampling idea while using logistic regression for
    the binary reward problem: bought vs. did not buy.
    """

    def __init__(
        self,
        n_arms,
        n_features,
        alpha=0.50,
        lambda_prior=1.00,
        seed=42,
        n_bootstrap_models=10,
    ):
        self.n_arms = n_arms
        self.n_features = n_features
        self.n_bootstrap_models = n_bootstrap_models
        self.rng = np.random.default_rng(seed)

        # These are kept in the function signature so simulation.py does not need to change.
        # The logistic version does not use the old linear-bandit alpha/lambda_prior directly.
        self.alpha = alpha
        self.lambda_prior = lambda_prior

        self.models = []

        for arm in range(n_arms):
            arm_models = []

            for model_id in range(n_bootstrap_models):
                model = SGDClassifier(
                    loss="log_loss",
                    penalty="l2",
                    alpha=0.001,
                    random_state=seed + arm * 100 + model_id,
                )

                # Initialize the model with one fake non-purchase and one fake purchase.
                # This lets predict_proba work before real observations arrive.
                X_init = np.zeros((2, n_features))
                y_init = np.array([0, 1])

                model.partial_fit(
                    X_init,
                    y_init,
                    classes=np.array([0, 1]),
                )

                arm_models.append(model)

            self.models.append(arm_models)

    def select_arm(self, context_vector):
        context_vector = context_vector.reshape(1, -1)

        scores = []

        for arm in range(self.n_arms):
            # Sample one logistic model for this arm
            model_index = self.rng.integers(0, self.n_bootstrap_models)
            model = self.models[arm][model_index]

            # Predict probability of purchase
            purchase_probability = model.predict_proba(context_vector)[0, 1]

            scores.append(purchase_probability)

        return int(np.argmax(scores))

    def update(self, context_vector, arm, reward):
        context_vector = context_vector.reshape(1, -1)
        reward_array = np.array([reward])

        # Bootstrap update:
        # Each model for the chosen arm gets updated a random number of times.
        # This creates variation across models, which acts like uncertainty.
        for model in self.models[arm]:
            bootstrap_weight = self.rng.poisson(1)

            if bootstrap_weight > 0:
                model.partial_fit(
                    context_vector,
                    reward_array,
                    sample_weight=np.array([bootstrap_weight]),
                )




# import numpy as np


# class RandomPolicy:
#     """
#     Randomly chooses one of the PDP arms.
#     This is our simplest baseline.
#     """

#     def __init__(self, n_arms, seed=42):
#         self.n_arms = n_arms
#         self.rng = np.random.default_rng(seed)

#     def select_arm(self, context_vector):
#         return self.rng.integers(0, self.n_arms)

#     def update(self, context_vector, arm, reward):
#         pass


# class EpsilonGreedyPolicy:
#     """
#     Epsilon-greedy policy.

#     Most of the time it chooses the arm with the best average reward so far.
#     Some of the time it explores randomly.
#     """

#     def __init__(self, n_arms, epsilon=0.10, seed=42):
#         self.n_arms = n_arms
#         self.epsilon = epsilon
#         self.rng = np.random.default_rng(seed)

#         self.counts = np.zeros(n_arms)
#         self.reward_sums = np.zeros(n_arms)

#     def select_arm(self, context_vector):
#         # Make sure every arm gets tried at least once
#         untried_arms = np.where(self.counts == 0)[0]
#         if len(untried_arms) > 0:
#             return self.rng.choice(untried_arms)

#         # Explore
#         if self.rng.random() < self.epsilon:
#             return self.rng.integers(0, self.n_arms)

#         # Exploit
#         average_rewards = self.reward_sums / self.counts
#         return int(np.argmax(average_rewards))

#     def update(self, context_vector, arm, reward):
#         self.counts[arm] += 1
#         self.reward_sums[arm] += reward


# class ThompsonSamplingPolicy:
#     """
#     Contextual Thompson Sampling using a simple linear model per arm.

#     Each PDP arm has its own weight estimate.
#     The policy samples possible weights, scores each arm, and chooses the arm
#     with the highest sampled score.
#     """

#     def __init__(self, n_arms, n_features, alpha=0.50, lambda_prior=1.00, seed=42):
#         self.n_arms = n_arms
#         self.n_features = n_features
#         self.alpha = alpha
#         self.lambda_prior = lambda_prior
#         self.rng = np.random.default_rng(seed)

#         self.A = []
#         self.b = []

#         for _ in range(n_arms):
#             self.A.append(lambda_prior * np.eye(n_features))
#             self.b.append(np.zeros(n_features))

#     def select_arm(self, context_vector):
#         scores = []

#         for arm in range(self.n_arms):
#             A_inv = np.linalg.inv(self.A[arm])
#             theta_mean = A_inv @ self.b[arm]
#             theta_cov = (self.alpha ** 2) * A_inv

#             sampled_theta = self.rng.multivariate_normal(theta_mean, theta_cov)
#             score = context_vector @ sampled_theta

#             scores.append(score)

#         return int(np.argmax(scores))

#     def update(self, context_vector, arm, reward):
#         x = context_vector.reshape(-1, 1)

#         self.A[arm] += x @ x.T
#         self.b[arm] += reward * context_vector