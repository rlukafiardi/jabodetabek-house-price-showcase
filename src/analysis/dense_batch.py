"""E27: does the dense 2025-04/05 batch (357 + 251 of the 3,469 fitted rows, 20-45 listings a day against 6) help or hurt?
Paired CV on identical folds, both schemes, three arms: reference; training without the batch; control that drops the same
number of random non-batch rows (separates "the batch is odd" from "fewer rows"). Scored on all rows and on non-batch rows only
(the batch rows are never a model's future input). Report only: nothing in the model changes."""

import numpy as np
import pandas as pd

from src.modeling.compare_targets import REPEATS, split_folds
from src.modeling.dataset import load_usable
from src.modeling.ensemble import MODEL_FEATURES, add_words, ensemble

MONTHS = ("2025-04", "2025-05")
model = ensemble(MODEL_FEATURES, text=True)


def run(df: pd.DataFrame, in_batch: np.ndarray, scheme: str, repeat: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(repeat)
    pred = {arm: np.empty(len(df)) for arm in ("reference", "no batch", "random drop")}
    for train_idx, test_idx in split_folds(df, scheme, repeat):
        test = df.iloc[test_idx]
        batch_train = in_batch[train_idx]
        other = train_idx[~batch_train]
        control = np.setdiff1d(train_idx, rng.choice(other, batch_train.sum(), replace=False))
        pred["reference"][test_idx] = model(df.iloc[train_idx], test)
        pred["no batch"][test_idx] = model(df.iloc[other], test)
        pred["random drop"][test_idx] = model(df.iloc[control], test)
    return pred


if __name__ == "__main__":
    df = add_words(load_usable(fitted=True)).reset_index(drop=True)
    in_batch = pd.to_datetime(df.created_at).dt.strftime("%Y-%m").isin(MONTHS).to_numpy()
    print(f"{len(df)} rows, {in_batch.sum()} in the batch", flush=True)
    for scheme in ("random", "spatial"):
        rows = []
        for repeat in range(REPEATS):
            for arm, p in run(df, in_batch, scheme, repeat).items():
                ape = np.abs(np.exp(p) * df.land_area - df.price) / df.price
                rows.append((arm, repeat, np.median(ape), np.median(ape[~in_batch])))
        out = pd.DataFrame(rows, columns=["arm", "repeat", "all", "non_batch"])
        ref = out[out.arm == "reference"].set_index("repeat")
        for arm in ("reference", "no batch", "random drop"):
            o = out[out.arm == arm].set_index("repeat")
            d_all, d_nb = (o["all"] - ref["all"]) * 100, (o.non_batch - ref.non_batch) * 100
            print(
                f"{scheme:8s} {arm:12s} median APE all {o['all'].mean():.1%} non-batch {o.non_batch.mean():.1%} | "
                f"vs reference all {d_all.mean():+.2f} ({int((d_all < 0).sum())}/{len(o)} better), "
                f"non-batch {d_nb.mean():+.2f} ({int((d_nb < 0).sum())}/{len(o)} better)",
                flush=True,
            )
