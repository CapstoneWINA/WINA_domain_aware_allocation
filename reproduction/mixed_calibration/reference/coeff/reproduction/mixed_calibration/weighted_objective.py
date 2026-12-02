"""Two optional coefficient objectives, using the same sample errors as mixed-mean."""
import math
from mixed_objective import aggregate as original_aggregate


WEIGHTED = ("mean_max", "mean_std")


def objective_spec(name, coefficient=None):
    if name in WEIGHTED:
        if coefficient is None or not math.isfinite(coefficient) or coefficient < 0:
            raise ValueError("A finite nonnegative --coefficient is required for mean_max/mean_std")
        return {"name": name, "coefficient": float(coefficient) or 0.0}
    if coefficient is not None:
        raise ValueError("--coefficient applies only to mean_max or mean_std")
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
    sd = math.sqrt(math.fsum((v-mu)**2 for v in means)/len(means))
    worst = max(means)
    result.update(mean=mu, worst=worst, std=sd,
                  objective=mu + coefficient * (worst if name == "mean_max" else sd))
    return result
