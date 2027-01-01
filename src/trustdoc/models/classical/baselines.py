from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def build_logistic_regression(
    seed: int = 42,
    max_iter: int = 1000,
    c: float = 1.0,
) -> LogisticRegression:
    return LogisticRegression(
        C=c,
        solver="lbfgs",
        max_iter=max_iter,
        random_state=seed,
    )


def build_random_forest(
    seed: int = 42,
    n_estimators: int = 100,
    max_depth: int | None = None,
) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=seed,
        n_jobs=1,
    )
