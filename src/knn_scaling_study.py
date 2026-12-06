import json
import time

import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

from src.config import N_SPLITS, RESULTS_DIR
from src.data_loader import load_split


def main():
    X_train, y_train, subjects = load_split("train")
    cv = GroupKFold(n_splits=N_SPLITS)

    parameter_grid = {
        "clf__n_neighbors": [5, 11],
        "clf__weights": ["uniform", "distance"],
    }

    results = []

    for scaling in ["standardized", "unscaled"]:
        scaler = (
            StandardScaler()
            if scaling == "standardized"
            else "passthrough"
        )

        pipeline = Pipeline([
            ("scaler", scaler),
            ("clf", KNeighborsClassifier()),
        ])

        search = GridSearchCV(
            pipeline,
            parameter_grid,
            cv=cv,
            scoring="f1_macro",
            n_jobs=1,
            refit=False,
        )

        start = time.perf_counter()
        search.fit(X_train, y_train, groups=subjects)
        elapsed = time.perf_counter() - start

        results.append({
            "scaling": scaling,
            "cv_f1_macro": search.best_score_,
            "cv_f1_macro_std": search.cv_results_[
                "std_test_score"
            ][search.best_index_],
            "search_time_s": elapsed,
            "best_params": json.dumps(
                search.best_params_, sort_keys=True
            ),
        })

    results_df = pd.DataFrame(results)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_file = RESULTS_DIR / "knn_scaling_comparison.csv"
    results_df.to_csv(output_file, index=False)

    print("\nKNN: Effect of standardization")
    print(results_df.to_string(index=False))

    standardized = results_df.loc[
        results_df["scaling"] == "standardized",
        "cv_f1_macro"
    ].iloc[0]

    unscaled = results_df.loc[
        results_df["scaling"] == "unscaled",
        "cv_f1_macro"
    ].iloc[0]

    print(f"\nMacro F1 difference: {standardized - unscaled:+.4f}")
    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()
