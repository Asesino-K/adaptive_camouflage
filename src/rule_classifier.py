"""
Rule-based classifier.
"""


def classify_by_rules(features: dict):
    """
    Classify underwater environment using handcrafted rules.

    Categories:
        sand, rock, seaweed, open_water, coral
    """

    green_ratio = features["green_ratio"]
    blue_ratio = features["blue_ratio"]
    yellow_brown_ratio = features["yellow_brown_ratio"]
    edge_density = features["edge_density"]
    gray_variance = features["gray_variance"]
    laplacian_variance = features["laplacian_variance"]
    direction_score = features["direction_score"]
    mean_v = features["mean_V"]

    # Open water: blue and low texture
    if blue_ratio > 0.25 and edge_density < 0.08 and gray_variance < 900:
        return "open_water"

    # Seaweed: green and directional texture
    if green_ratio > 0.18 and direction_score > 0.08:
        return "seaweed"

    # Rock: high edge density and high texture variation
    if edge_density > 0.12 or laplacian_variance > 600:
        return "rock"

    # Sand: yellow/brown, low edge, relatively smooth
    if yellow_brown_ratio > 0.18 and edge_density <= 0.12:
        return "sand"

    # Coral: complex color and texture
    if gray_variance > 1000 and edge_density > 0.08:
        return "coral"

    # fallback
    if mean_v < 80:
        return "rock"

    return "sand"
