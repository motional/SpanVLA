import lzma
import pickle
from collections import OrderedDict

import numpy as np
from navsim.common.dataclasses import Trajectory
from navsim.common.dataloader import MetricCacheLoader
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
    PDMSimulator,
)
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    BBCoordsIndex,
    WeightedMetricIndex,
)
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from models.utils.grpo import behavior_reward


class RFTScorer(PDMScorer):
    def _aggregate_scores(self):
        safety = self._multi_metrics
        direction = self._weighted_metrics[[WeightedMetricIndex.DRIVING_DIRECTION]]
        self._multi_metrics = np.concatenate([safety, direction], axis=0)
        try:
            scores = super()._aggregate_scores()
            # pdm_score stacks the cached reference first and prediction second.
            self.safety = float(self._multi_metrics[:, 1].prod())
            return scores
        finally:
            self._multi_metrics = safety


class PDM_Reward:
    def __init__(self, metric_cache_path, metric_cache_memo_size=1, reward_config=None):
        self.reward_config = reward_config or {}
        self._metric_cache_memo = OrderedDict()
        self._metric_cache_memo_size = metric_cache_memo_size
        self.metric_cache_loader = MetricCacheLoader(metric_cache_path)
        self.future_sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
        self.simulator = PDMSimulator(self.future_sampling)
        self.scorer = RFTScorer(
            self.future_sampling, vehicle_parameters=get_pacifica_parameters()
        )

    def _load_metric_cache(self, token):
        """Returns (metric_cache, True) for a token in the cache, else (None, False)."""
        if token not in self.metric_cache_loader.metric_cache_paths:
            print(
                f"Token {token} not found in metric cache map. Skipping this scenario."
            )
            return (None, False)
        memo = self._metric_cache_memo
        if self._metric_cache_memo_size >= 1 and token in memo:
            memo.move_to_end(token)
            return (memo[token], True)
        metric_cache_path = self.metric_cache_loader.metric_cache_paths[token]
        with lzma.open(metric_cache_path, "rb") as f:
            metric_cache = pickle.load(f)
        if self._metric_cache_memo_size >= 1:
            memo[token] = metric_cache
            while len(memo) > self._metric_cache_memo_size:
                memo.popitem(last=False)
        return (metric_cache, True)

    def rl_pdm_score(self, trajectory, token, label="positive"):
        """Return total before CoT, raw driving score and cache validity."""
        metric_cache, in_cache = self._load_metric_cache(token)
        if not in_cache:
            return (0.0, 0.0, False)
        try:
            result = pdm_score(
                metric_cache=metric_cache,
                model_trajectory=trajectory,
                future_sampling=self.future_sampling,
                simulator=self.simulator,
                scorer=self.scorer,
            )
            driving = float(result.score)
            if label == "positive":
                return driving, driving, True
            centers = self.scorer._ego_coords[:, :, BBCoordsIndex.CENTER]
            ade = float(np.linalg.norm(centers[1] - centers[0], axis=-1).mean())
        except Exception as e:
            print(
                f"Reward calculation failed for token {token}: {e}. Skipping this scenario."
            )
            return (0.0, 0.0, False)

        weight = self.scorer._config.weighted_metrics_array.sum()
        reward = behavior_reward(
            driving, label, ade, self.scorer.safety, weight, self.reward_config
        )
        return reward, driving, True


__all__ = ["PDM_Reward", "Trajectory", "TrajectorySampling"]
