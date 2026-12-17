"""Prespecified repeatability and paired-accuracy estimands. Array axes: problem, seed, action."""
def gate_counts(y, min_discordant=12, min_repeated=6):
    import numpy as np
    if y.shape != (80, 4, 2):
        raise ValueError("The gate requires the entire discovery partition, two actions and four seeds")
    delta = y[:, :, 1] - y[:, :, 0]
    discordant = np.any(delta != 0, axis=1)
    repeated = (delta[:, :2].sum(axis=1) > 0) & (delta[:, 2:].sum(axis=1) > 0)
    d, r = int(discordant.sum()), int(repeated.sum())
    return dict(discordant_problems=d, repeated_sampling_wins=r, problems=80,
                thresholds=[min_discordant, min_repeated], passed=d >= min_discordant and r >= min_repeated)


def interval(values, draws=10000, seed=271828):
    import numpy as np
    v = np.asarray(values, dtype=float)
    indices = np.random.default_rng(seed).integers(0, len(v), size=(draws, len(v)))
    return [float(x) for x in np.quantile(v[indices].mean(axis=1), [.025, .975])]


def paired(y, first, second, draws=10000, seed=271828):
    d = y[:, :, second] - y[:, :, first]
    lo, hi = interval(d.mean(axis=1), draws, seed)
    return dict(accuracy_difference=float(d.mean()), interval_95=[lo, hi], gains=int((d > 0).sum()),
                losses=int((d < 0).sum()), ties=int((d == 0).sum()), problems=int(y.shape[0]),
                support_for_gain=lo > 0)


def transfer(outcomes, tokens, latency, names):
    import numpy as np
    n, seeds, arms = outcomes.shape
    if seeds != 4 or arms != len(names) or not n:
        raise ValueError("Expected complete four-seed problem blocks")
    folds, choices, unique = [], [], []
    for select, score in ((slice(0, 2), slice(2, 4)), (slice(2, 4), slice(0, 2))):
        train = outcomes[:, select, :].mean(axis=1)
        choice = train.argmax(axis=1)
        fixed = int(train.mean(axis=0).argmax())
        choices.append(choice)
        unique.append((train == train.max(axis=1, keepdims=True)).sum(axis=1) == 1)
        freq = np.bincount(choice, minlength=arms) / n
        fold = dict(fixed=names[fixed], choice_counts={a: int(round(n*f)) for a,f in zip(names, freq)})
        for label, values in (("accuracy", outcomes), ("mean_tokens", tokens), ("mean_seconds", latency)):
            test = values[:, score, :].mean(axis=1)
            fold[label] = dict(transfer=float(test[np.arange(n), choice].mean()),
                               fixed=float(test[:, fixed].mean()), random_mix=float((test @ freq).mean()))
        folds.append(fold)
    stable = unique[0] & unique[1] & (choices[0] == choices[1])
    counts = {name: int(np.sum(stable & (choices[0] == i))) for i, name in enumerate(names)}
    means = {label: {method: sum(f[label][method] for f in folds)/2 for method in ("transfer", "fixed", "random_mix")}
             for label in ("accuracy", "mean_tokens", "mean_seconds")}
    return dict(problems=n, halves=folds, both_directions=means, stable_unique_by_action=counts,
                stable_unique_problems=int(stable.sum()), stable_winner_types=sum(v > 0 for v in counts.values()))
