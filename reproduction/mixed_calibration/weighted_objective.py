"""Two optional coefficient objectives, using the same sample errors as mixed-mean."""
import math
from mixed_objective import DOMAINS, aggregate as original_aggregate


NORMALIZED = "mean_max_normalized"
WEIGHTED = ("mean_max", "mean_std", NORMALIZED)


def objective_spec(name, coefficient=None):
    if name in WEIGHTED:
        if coefficient is None or not math.isfinite(coefficient) or coefficient < 0:
            raise ValueError("A weighted objective requires a finite nonnegative --coefficient")
        return {"name": name, "coefficient": float(coefficient) or 0.0}
    if coefficient is not None:
        raise ValueError("--coefficient applies only to a weighted objective")
    return name


def aggregate(errors, domains, objective="mean"):
    if isinstance(objective, str):
        return original_aggregate(errors, domains, objective)
    name, coefficient = objective["name"], objective["coefficient"]
    if name not in WEIGHTED:
        raise ValueError("Unknown coefficient objective")
    result = original_aggregate(errors, domains, "mean")
    means = tuple(result["domain_means"].values())
    mu = result["objective"]
    if name == NORMALIZED:
        # Only the raw mean is available until every feasible trial has been evaluated.
        result["mean"] = mu
        return result
    sd = math.sqrt(math.fsum((v-mu)**2 for v in means)/len(means))
    worst = max(means)
    result.update(mean=mu, worst=worst, std=sd,
                  objective=mu + coefficient * (worst if name == "mean_max" else sd))
    return result


def is_normalized(objective):
    return isinstance(objective, dict) and objective["name"] == NORMALIZED


def apply_candidate_scale(row, scales, scale_mean, coefficient):
    # A zero scale means all feasible trials have zero error in that domain.
    ratios = {d: row["domain_means"][d] / scales[d] for d in DOMAINS if scales[d] > 0}
    scaled_max = scale_mean * max(ratios.values(), default=0.0)
    score = row["mean"] + coefficient * scaled_max
    if not math.isfinite(score):
        raise ValueError("Nonfinite normalized objective")
    row.update(relative_errors=ratios, scaled_max=scaled_max, objective=score)


def select_normalized(trials, coefficient):
    scales = {d: math.fsum(t["domain_means"][d] for t in trials) / len(trials) for d in DOMAINS}
    scale_mean = math.fsum(scales.values()) / len(DOMAINS)
    for row in trials:
        apply_candidate_scale(row, scales, scale_mean, coefficient)
    return min(trials, key=lambda t: t["objective"]), scales, scale_mean
