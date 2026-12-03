"""Domain-balanced greedy objective; no ML dependencies in this module."""
from collections import Counter
import math

DOMAINS = ("general", "math", "code")
COUNTS = {"general": 14, "math": 13, "code": 13}
WEIGHTS = {"q": 1, "k": 1/7, "v": 1/7, "o": 1,
           "gate": 5.2857, "up": 5.2857, "down": 5.2857}


def aggregate(errors, domains, objective="mean"):
    if objective == "worst":
        # Reuse the exact validation and per-domain means used by mixed-mean.
        result = aggregate(errors, domains, "mean")
        result["objective"] = max(result["domain_means"].values())
        return result
    if objective not in ("mean", "sum"):
        raise ValueError("Unknown objective")
    if len(errors) != len(domains) or not errors:
        raise ValueError("Error/domain count mismatch")
    counts = Counter(domains)
    if set(counts) != set(DOMAINS):
        raise ValueError("All three domains are required")
    values = [float(value) for value in errors]
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Nonfinite or negative activation error")
    means = {domain: math.fsum(value for value, label in zip(values, domains) if label == domain)
             / counts[domain] for domain in DOMAINS}
    total = math.fsum(values)
    return {"objective": math.fsum(means.values()) / 3 if objective == "mean" else total,
            "domain_means": means, "sample_sum": total, "counts": dict(counts)}


def effective(sparsities):
    return sum(WEIGHTS[key] * sparsities[key] for key in WEIGHTS) / sum(WEIGHTS.values())


def candidates(sparsities, step=0.025):
    """Preserve upstream projection order and increments; forbid >100% candidates."""
    for projection in WEIGHTS:
        proposal = dict(sparsities)
        proposal[projection] += step / WEIGHTS[projection]
        if proposal[projection] <= 1.0 + 1e-12:
            # Admit a mathematically exact 1.0 reached via repeated floating
            # additions, but never turn a real overshoot (e.g. 1.05) into a step.
            proposal[projection] = min(1.0, proposal[projection])
            yield projection, proposal


def choose_candidate(sparsities, evaluate, step=0.025):
    trials = []
    for projection, proposal in candidates(sparsities, step):
        result = evaluate(proposal)
        if not math.isfinite(result["objective"]):
            raise ValueError("Nonfinite candidate objective")
        trials.append({"projection": projection, "sparsities": proposal, **result})
    if not trials:
        raise ValueError("No valid candidate remains")
    # min preserves the upstream first-projection tie break.
    return min(trials, key=lambda item: item["objective"]), trials
