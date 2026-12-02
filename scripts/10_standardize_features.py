from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

ROOT = Path("data/processed/funsd")


def main():
    with np.load(ROOT / "train.npz") as train:
        x_train = train["X"]

    scaler = StandardScaler()
    scaler.fit(x_train)

    for split in ("train", "validation"):
        with np.load(ROOT / f"{split}.npz") as data:
            output = {key: data[key] for key in data.files}

        x_scaled = scaler.transform(output["X"]).astype(np.float32)

        assert np.isfinite(x_scaled).all()

        output["X"] = x_scaled

        np.savez_compressed(
            ROOT / f"{split}_scaled.npz",
            **output,
        )

        print(f"\n===== {split.upper()} =====")
        print(f"Shape: {x_scaled.shape}")
        print(f"Mean: {x_scaled.mean():.6f}")
        print(f"Std: {x_scaled.std():.6f}")

    np.savez_compressed(
        ROOT / "scaler.npz",
        mean=scaler.mean_,
        scale=scaler.scale_,
    )

    print("\nScaler fitted on training data only.")
    print("Standardization completed.")


if __name__ == "__main__":
    main()
