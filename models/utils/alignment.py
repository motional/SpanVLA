"""Action-reasoning alignment check for the GRPO reward."""

import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

STRAIGHT = "straight"
LEFT_TURN = "left turn"
RIGHT_TURN = "right turn"
LANE_CHANGE_LEFT = "change lane to left"
LANE_CHANGE_RIGHT = "change lane to right"
ACCELERATE = "accelerate"
DECELERATE = "decelerate"
MANEUVERS = (
    STRAIGHT,
    LEFT_TURN,
    RIGHT_TURN,
    LANE_CHANGE_LEFT,
    LANE_CHANGE_RIGHT,
    ACCELERATE,
    DECELERATE,
)
DEFAULT_PRIORITY = (
    LEFT_TURN,
    RIGHT_TURN,
    LANE_CHANGE_LEFT,
    LANE_CHANGE_RIGHT,
    DECELERATE,
    ACCELERATE,
    STRAIGHT,
)


def _lane_change_patterns(side: str) -> List[str]:
    return [
        f"chang(?:e|es|ing)\\s+(?:the\\s+|a\\s+)?lanes?\\s+(?:to|towards)\\s+(?:the\\s+)?{side}",
        f"lane\\s+change\\s+(?:to|towards)\\s+(?:the\\s+)?{side}",
        f"{side}(?:ward)?\\s+lane\\s+change",
        f"chang(?:e|es|ing)\\s+(?:in)?to\\s+the\\s+{side}\\s+lane",
        f"(?:move|moves|moving|shift|shifts|shifting|merge|merges|merging)\\s+(?:in)?to\\s+the\\s+{side}\\s+lane",
        f"merg(?:e|es|ing)\\s+{side}",
    ]


def _turn_patterns(side: str) -> List[str]:
    return [
        f"turn(?:s|ing)?\\s+(?:to\\s+the\\s+)?{side}",
        f"{side}\\s+turn",
        f"make\\s+a\\s+{side}",
    ]


KEYWORD_PATTERNS: Dict[str, List[str]] = {
    LEFT_TURN: _turn_patterns("left"),
    RIGHT_TURN: _turn_patterns("right"),
    LANE_CHANGE_LEFT: _lane_change_patterns("left"),
    LANE_CHANGE_RIGHT: _lane_change_patterns("right"),
    ACCELERATE: [
        "accelerat(?:e|es|ing|ion)",
        "speed(?:s|ing)?\\s+up",
        "increas(?:e|es|ing)\\s+(?:the\\s+|its\\s+|our\\s+)?speed",
    ],
    DECELERATE: [
        "decelerat(?:e|es|ing|ion)",
        "slow(?:s|ing)?\\s+down",
        "reduc(?:e|es|ing)\\s+(?:the\\s+|its\\s+|our\\s+)?speed",
        "brak(?:e|es|ing)",
        "(?<!bus\\s)stop(?:s|ping)?(?!\\s+(?:sign|line|bar))",
        "come\\s+to\\s+a\\s+(?:full\\s+|complete\\s+)?stop",
        "yield(?:s|ing)?",
    ],
    STRAIGHT: [
        "straight",
        "(?:go|goes|going|move|moves|moving|drive|drives|driving|proceed|proceeds|proceeding|continue|continues|continuing|keep|keeps|keeping)\\s+forward",
        "keep(?:s|ing)?\\s+(?:the\\s+|its\\s+|our\\s+|the\\s+current\\s+)?lane",
        "stay(?:s|ing)?\\s+in\\s+(?:the\\s+|its\\s+|our\\s+|the\\s+current\\s+)?lane",
        "lane\\s+keeping",
        "follow(?:s|ing)?\\s+the\\s+lane",
        "maintain(?:s|ing)?\\s+(?:a\\s+|the\\s+|its\\s+|our\\s+)?(?:constant|current|steady)\\s+speed",
    ],
}
_COMPILED_PATTERNS = {
    label: [re.compile(f"\\b{p}\\b", re.IGNORECASE) for p in patterns]
    for label, patterns in KEYWORD_PATTERNS.items()
}
_NEGATION = re.compile(
    "(?:\\b(?:not|no|never|without|avoid\\w*)\\b|n't)[^.,;:!?\\n]*$", re.IGNORECASE
)
_NEGATION_WINDOW = 30
_THINK_START, _THINK_END, _ANSWER_START, _ACTION_PREFIX = (
    "<think>",
    "</think>",
    "<answer>",
    "<action_",
)


def extract_reasoning(completion_text: str) -> str:
    """Text inside <think>...</think>, or before <answer> / the first action token if there is no <think>."""
    text = completion_text
    if _THINK_START in text:
        text = text.split(_THINK_START, 1)[1]
    for end in (_THINK_END, _ANSWER_START, _ACTION_PREFIX):
        text = text.split(end, 1)[0]
    return text.strip()


class ActionReasoningAlignment:
    def __init__(self, config: Optional[dict] = None):
        """:param config: rl.alignment section of the config:"""
        config = config or {}
        self.penalty = float(config.get("penalty", 1.0))
        self.priority = tuple(config.get("priority", DEFAULT_PRIORITY))
        if sorted(self.priority) != sorted(MANEUVERS):
            raise ValueError(
                f"rl.alignment.priority must list each of {MANEUVERS} once, got {self.priority}"
            )
        self.decision_markers = [
            m.lower()
            for m in config.get("decision_markers", ["final action", "final decision"])
        ]
        self.turn_heading = math.radians(float(config.get("turn_heading_deg", 25.0)))
        self.lane_change_lateral = float(config.get("lane_change_lateral_m", 2.0))
        self.speed_change = float(config.get("speed_change_mps", 2.0))
        self.stationary_speed = float(config.get("stationary_speed_mps", 0.5))

    def _highest_priority(self, labels) -> Optional[str]:
        return min(labels, key=self.priority.index) if labels else None

    def text_maneuver(self, reasoning: str) -> Optional[str]:
        """Label of the reasoning text, None if it names no maneuver."""
        lowered = reasoning.lower()
        for marker in self.decision_markers:
            idx = lowered.rfind(marker)
            if idx >= 0:
                reasoning = reasoning[idx + len(marker) :]
                break
        found = set()
        for label, patterns in _COMPILED_PATTERNS.items():
            for pattern in patterns:
                for match in pattern.finditer(reasoning):
                    if not _NEGATION.search(
                        reasoning[
                            max(0, match.start() - _NEGATION_WINDOW) : match.start()
                        ]
                    ):
                        found.add(label)
                        break
                if label in found:
                    break
        return self._highest_priority(found)

    def trajectory_maneuver(self, poses, interval_length: float) -> str:
        """Label of a trajectory."""
        poses = np.asarray(
            poses.detach().cpu() if hasattr(poses, "detach") else poses,
            dtype=np.float64,
        )
        xy = np.concatenate([np.zeros((1, 2)), poses[:, :2]], axis=0)
        step_speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / interval_length
        heading_change = math.atan2(math.sin(poses[-1, 2]), math.cos(poses[-1, 2]))
        path_length = step_speed.sum() * interval_length
        arc_lateral = (
            path_length * (1 - math.cos(heading_change)) / heading_change
            if heading_change
            else 0.0
        )
        lateral_offset = poses[-1, 1] - arc_lateral
        found = set()
        if abs(heading_change) >= self.turn_heading:
            found.add(LEFT_TURN if heading_change > 0 else RIGHT_TURN)
        elif abs(lateral_offset) >= self.lane_change_lateral:
            found.add(LANE_CHANGE_LEFT if lateral_offset > 0 else LANE_CHANGE_RIGHT)
        if step_speed.max() < self.stationary_speed:
            found.add(DECELERATE)
        else:
            speed_change = step_speed[-1] - step_speed[0]
            if speed_change >= self.speed_change:
                found.add(ACCELERATE)
            elif speed_change <= -self.speed_change:
                found.add(DECELERATE)
        return self._highest_priority(found) or STRAIGHT

    def check(
        self, completion_text: str, poses, interval_length: float
    ) -> Tuple[Optional[bool], Optional[str], str]:
        """Returns (aligned, text label, trajectory label); aligned is None if the reasoning names no maneuver."""
        traj_label = self.trajectory_maneuver(poses, interval_length)
        text_label = self.text_maneuver(extract_reasoning(completion_text))
        if text_label is None:
            return (None, None, traj_label)
        return (text_label == traj_label, text_label, traj_label)
