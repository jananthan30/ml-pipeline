"""Fixed common search space. Codes are identifiers, never executable expressions."""
MENU = {
    "B0": ("boost", "HistGradientBoosting 100 iterations, 15 leaves, minimum leaf 20, squared error"),
    "B1": ("boost", "HistGradientBoosting 180 iterations, 15 leaves, minimum leaf 8, squared error"),
    "B2": ("boost", "HistGradientBoosting 160 iterations, 15 leaves, minimum leaf 10, absolute error"),
    "B3": ("boost", "HistGradientBoosting 150 iterations, 7 leaves, minimum leaf 20, squared error"),
    "F1": ("forest", "ExtraTrees, minimum leaf 1, all features"),
    "F2": ("forest", "ExtraTrees, minimum leaf 4, 80 percent features"),
    "F3": ("forest", "RandomForest, minimum leaf 2, all features"),
    "K1": ("kernel", "RBF SVR C=10, gamma=scale"),
    "K2": ("kernel", "RBF SVR C=3, gamma=0.3 / n_features"),
    "K3": ("kernel", "RBF SVR C=30, gamma=scale"),
    "P1": ("quadratic", "Degree two polynomial features, ridge alpha=10"),
    "P2": ("quadratic", "Degree two polynomial features, ridge alpha=100"),
}
