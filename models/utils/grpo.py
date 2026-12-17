"""GRPO reward and policy math, independent of NAVSIM and Lightning."""

import torch


def behavior_reward(driving, label, ade, safety, driving_weight, config):
    """Mix the signed reference term into the gated PDM weighted average."""
    if label == "positive":
        return driving
    threshold, weight, sign = {
        "negative": (2.5, 5.0, -1),
        "recovery": (0.8, 2.0, 1),
    }[label]
    settings = config.get(label, {})
    threshold = settings.get("threshold_m", threshold)
    weight = settings.get("weight", weight)
    if threshold <= 0 or weight < 0:
        raise ValueError("Expected a positive threshold and nonnegative weight")
    match = max(0.0, min(1.0, 1 - ade / threshold))
    return (driving_weight * driving + safety * weight * sign * match) / (
        driving_weight + weight
    )


def group_baseline(rewards, driving, config):
    """Inputs are unscaled valid global rewards. The anchor adds no policy sample."""
    anchor = config.get("virtual_anchor", 1.0)
    active = bool((driving == 0).all())
    if config.get("virtual_anchor_mode", "all_zero") == "low_std":
        cap = config.get("virtual_anchor_reward_cap")
        scale = config["reward"].get("scale", 1.0)
        threshold = config.get("virtual_anchor_threshold", 1e-6)
        active = bool((rewards * scale).std(unbiased=False) < threshold) and (
            cap is None or float(rewards.mean()) < cap
        )
    elif config.get("virtual_anchor_mode", "all_zero") != "all_zero":
        raise ValueError("Unknown virtual_anchor_mode")
    if active and anchor is not None and anchor is not False:
        return (rewards.sum() + float(anchor)) / (rewards.numel() + 1), True
    return rewards.mean(), False


def policy_surrogate(logps, advantages, clip, old_logps=None):
    mode = clip.get("type", "norm")
    if mode == "norm":
        return torch.exp(logps - logps.detach()) * advantages
    if mode != "asy" or old_logps is None:
        raise ValueError("Expected norm or asy with rollout log probabilities")
    low, high = clip.get("low", -0.2), clip.get("high", 0.1)
    if not -1 <= low <= 0 <= high:
        raise ValueError("Invalid asymmetric clipping range")
    ratio = torch.exp(logps.float() - old_logps.detach().float())
    return torch.minimum(ratio * advantages, ratio.clamp(1 + low, 1 + high) * advantages)
