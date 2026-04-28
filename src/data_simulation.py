import numpy as np
import pandas as pd


DEVICE_TYPES = ["mobile", "desktop", "tablet"]
TRAFFIC_SOURCES = ["paid_search", "social", "organic", "email"]
PRODUCT_CATEGORIES = ["rings", "necklaces", "bracelets", "watches"]
PRICE_TIERS = ["low", "mid", "high"]


def generate_visitors(config):
    """
    Creates a synthetic visitor dataset.

    Each row represents one website visitor with simple PDP context features.
    """
    rng = np.random.default_rng(config.random_seed)

    rows = []

    for visitor_id in range(config.n_visitors):
        device_type = rng.choice(
            DEVICE_TYPES,
            p=[0.55, 0.35, 0.10],
        )

        traffic_source = rng.choice(
            TRAFFIC_SOURCES,
            p=[0.35, 0.25, 0.25, 0.15],
        )

        product_category = rng.choice(
            PRODUCT_CATEGORIES,
            p=[0.30, 0.25, 0.25, 0.20],
        )

        price_tier = rng.choice(
            PRICE_TIERS,
            p=[0.35, 0.45, 0.20],
        )

        # Popularity is a 0 to 1 score
        product_popularity = rng.beta(2, 2)

        row = {
            "visitor_id": visitor_id,
            "device_type": device_type,
            "traffic_source": traffic_source,
            "product_category": product_category,
            "price_tier": price_tier,
            "product_popularity": product_popularity,
        }

        rows.append(row)

    return pd.DataFrame(rows)


def encode_contexts(visitors_df, config):
    """
    Converts raw visitor context into numeric features.

    Categorical variables are one-hot encoded manually so the column order
    stays consistent every time we run the project.
    """
    df = visitors_df.copy()

    feature_columns = []

    # Intercept term
    df["intercept"] = 1.0
    feature_columns.append("intercept")

    # One-hot encode device type
    for value in DEVICE_TYPES:
        col_name = f"device_{value}"
        df[col_name] = (df["device_type"] == value).astype(float)
        feature_columns.append(col_name)

    # One-hot encode traffic source
    for value in TRAFFIC_SOURCES:
        col_name = f"traffic_{value}"
        df[col_name] = (df["traffic_source"] == value).astype(float)
        feature_columns.append(col_name)

    # One-hot encode product category
    for value in PRODUCT_CATEGORIES:
        col_name = f"category_{value}"
        df[col_name] = (df["product_category"] == value).astype(float)
        feature_columns.append(col_name)

    # One-hot encode price tier
    for value in PRICE_TIERS:
        col_name = f"price_{value}"
        df[col_name] = (df["price_tier"] == value).astype(float)
        feature_columns.append(col_name)

    # Continuous product popularity feature
    feature_columns.append("product_popularity")

    X = df[feature_columns].to_numpy(dtype=float)

    return X, feature_columns, df