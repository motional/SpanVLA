import math

import torch
import torch.nn.functional as F
from torch import nn


def positional_encoding(length, dim):
    position = torch.arange(length).float().unsqueeze(1)
    frequency = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000) / dim))
    encoding = torch.zeros(length, dim)
    encoding[:, 0::2] = torch.sin(position * frequency)
    encoding[:, 1::2] = torch.cos(position * frequency)
    return encoding


class FourierFeatures(nn.Module):
    """Fixed features for the two action deltas and flow time."""

    def __init__(self, dim, max_freq):
        super().__init__()
        self.register_buffer(
            "freqs", torch.logspace(0, math.log10(max_freq), dim // 2).repeat(3, 1)
        )

    def forward(self, action, time):
        values = (*action.unbind(-1), time.reshape(action.shape[0]))
        frequencies = self.freqs.to(action.dtype)
        features = []
        for axis, value in enumerate(values):
            angle = value[..., None] * frequencies[axis : axis + 1] * 2 * torch.pi
            features.append(
                torch.cat([angle.sin(), angle.cos()], dim=-1) * math.sqrt(2)
            )
        time_features = features.pop()[:, None].expand(-1, action.shape[1], -1)
        return torch.cat([*features, time_features], dim=-1)


class ActionSpace(nn.Module):
    """Normalize XY deltas and convert them back to trajectories."""

    def __init__(self, config):
        super().__init__()
        self.num_waypoints = config["num_waypoints"]
        self.action_dim = 2
        self.register_buffer(
            "norm_mean", torch.tensor(config["mean"], dtype=torch.float32)
        )
        self.register_buffer(
            "norm_std", torch.tensor(config["std"], dtype=torch.float32)
        )

    def traj_to_action(self, trajectory):
        xy = trajectory[..., : self.num_waypoints, :2]
        deltas = xy - F.pad(xy, (0, 0, 1, 0))[..., :-1, :]
        return (deltas - self.norm_mean[:2]) / self.norm_std[:2]

    def normalize_proprio(self, proprio):
        return (proprio - self.norm_mean) / self.norm_std

    def action_to_traj(self, action):
        return (action * self.norm_std[:2] + self.norm_mean[:2]).cumsum(dim=-2)


class ProprioceptionEncoder(nn.Module):
    """Condition action queries on the ego-motion history."""

    def __init__(self, dim, history, hidden, queries, heads, dropout):
        super().__init__()
        self.proprio_dim, self.history_len, self.num_queries = dim, history, queries
        self.input_proj = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.register_buffer(
            "history_pos_enc", positional_encoding(history, hidden), persistent=False
        )
        self.temporal_attn = nn.MultiheadAttention(
            hidden, heads, dropout=dropout, batch_first=True
        )
        self.temporal_norm = nn.LayerNorm(hidden)
        self.query_adapter = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden)
        )

    def forward(self, proprio):
        features = self.input_proj(proprio.to(self.input_proj[0].weight.dtype))
        features = features + self.history_pos_enc[None].to(features.dtype)
        attended, _ = self.temporal_attn(features, features, features)
        pooled = self.temporal_norm(features + attended).mean(dim=1)
        return self.query_adapter(pooled)[:, None].expand(-1, self.num_queries, -1)


class HistoryActionEncoder(nn.Module):
    """Predict the initial action deltas for flow matching."""

    def __init__(self, dim, history, latent, waypoints, noise):
        super().__init__()
        self.num_waypoints, self.noise_std = waypoints, noise
        self.encoder = nn.Sequential(
            nn.Linear(dim * history, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU()
        )
        self.latent_proj = nn.Linear(512, latent)
        self.output_proj = nn.Linear(latent, waypoints * 2)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight)
                nn.init.zeros_(layer.bias)
        nn.init.normal_(self.output_proj.weight, std=0.01)

    def forward(self, proprio, add_noise):
        if add_noise:
            proprio = proprio + torch.randn_like(proprio) * self.noise_std
        features = self.encoder(proprio.flatten(1))
        return self.output_proj(self.latent_proj(features)).view(
            -1, self.num_waypoints, 2
        )


class SparseKVCrossAttentionBlock(nn.Module):
    """Action self-attention, gated VLM cross-attention, then a feed-forward layer."""

    def __init__(self, hidden, heads, kv_dim, dropout):
        super().__init__()
        self.num_heads, self.head_dim = heads, hidden // heads
        self.self_attn_norm = nn.LayerNorm(hidden)
        self.self_q = nn.Linear(hidden, hidden)
        self.self_k = nn.Linear(hidden, hidden)
        self.self_v = nn.Linear(hidden, hidden)
        self.self_o = nn.Linear(hidden, hidden)
        self.cross_norm_q = nn.LayerNorm(hidden)
        self.k_adapter = nn.Linear(kv_dim, hidden, bias=False)
        self.v_adapter = nn.Linear(kv_dim, hidden, bias=False)
        self.q_proj = nn.Linear(hidden, hidden)
        self.o_proj = nn.Linear(hidden, hidden)
        self.cross_gate = nn.Parameter(torch.tensor(0.5))
        self.ffn = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden),
            nn.Dropout(dropout),
        )
        self.attn_dropout = nn.Dropout(dropout)

    def attention(self, query, key, value, mask=None):
        batch, length, hidden = query.shape
        query = query.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        scores = query @ key.transpose(-2, -1) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores + mask.to(scores.dtype)
        attended = self.attn_dropout(scores.softmax(dim=-1)) @ value
        return attended.transpose(1, 2).contiguous().view(batch, length, hidden)

    def forward(self, queries, kv_key, kv_value, kv_mask=None):
        normalized = self.self_attn_norm(queries)
        attended = self.attention(
            self.self_q(normalized), self.self_k(normalized), self.self_v(normalized)
        )
        queries = queries + self.self_o(attended)
        key = self.k_adapter(kv_key.transpose(1, 2).flatten(2))
        value = self.v_adapter(kv_value.transpose(1, 2).flatten(2))
        attended = self.attention(
            self.q_proj(self.cross_norm_q(queries)), key, value, kv_mask
        )
        queries = queries + self.cross_gate.tanh() * self.o_proj(attended)
        return queries + self.ffn(queries)


class EfficientBridge(nn.Module):
    """Sparse KV conditioning with a history-initialized action flow."""

    def __init__(self, config, action_space_config):
        super().__init__()
        hidden, heads = config["hidden_dim"], config["num_heads"]
        queries = config["num_queries"]
        if (
            action_space_config["action_dim"] != 2
            or queries != action_space_config["num_waypoints"]
        ):
            raise ValueError("Bridge requires one query per XY waypoint")
        dim, history = config.get("proprio_dim", 3), config["proprio_history_len"]
        dropout = config.get("dropout", 0.1)
        self.sparse_layer_indices = config["sparse_layer_indices"]
        self.action_space = ActionSpace(action_space_config)
        self.action_queries = nn.Parameter(torch.zeros(queries, hidden))
        nn.init.trunc_normal_(self.action_queries, std=0.02)
        self.register_buffer(
            "query_pos_enc", positional_encoding(queries, hidden), persistent=False
        )
        self.proprio_encoder = ProprioceptionEncoder(
            dim, history, hidden, queries, heads, dropout
        )
        self.proprio_gate = nn.Parameter(torch.tensor(0.5))
        self.cross_attn_blocks = nn.ModuleList(
            [
                SparseKVCrossAttentionBlock(
                    hidden, heads, config["vlm_kv_dim"], dropout
                )
                for _ in self.sparse_layer_indices
            ]
        )
        self.final_norm = nn.LayerNorm(hidden)

        flow = config["flow_matching"]
        fourier = flow.get("num_fourier_feats", 20)
        frequency = flow.get("timestep_max_freq", 100.0)
        self.flow_features = FourierFeatures(fourier, frequency)
        self.history_encoder = HistoryActionEncoder(
            dim,
            history,
            flow.get("latent_dim", 512),
            queries,
            flow.get("history_noise_std", 0.1),
        )
        self.action_flow_input_proj = nn.Sequential(
            nn.Linear(fourier * 3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.flow_state_gate = nn.Parameter(torch.tensor(0.0))
        self.action_flow_output_proj = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),
        )
        nn.init.normal_(self.action_flow_output_proj[-1].weight, std=0.01)
        nn.init.zeros_(self.action_flow_output_proj[-1].bias)
        self.x0_anchor_weight = flow.get("x0_anchor_weight", 0.1)
        self.fm_t_min, self.fm_t_max = flow.get("t_min", 0.001), flow.get("t_max", 1.0)
        self.num_inference_steps = flow.get("num_inference_steps", 5)
        if not 0 <= self.fm_t_min < self.fm_t_max <= 1 or self.num_inference_steps < 1:
            raise ValueError("Invalid flow time range or inference step count")

    def predict_action(
        self, kv_cache, proprio, gt_action=None, phase="inference", kv_mask=None
    ):
        training = phase == "training"
        batch = proprio.shape[0]
        dtype = self.action_queries.dtype
        sparse_kv = [
            tuple(tensor.detach() for tensor in kv_cache[index])
            for index in self.sparse_layer_indices
        ]
        start = self.history_encoder(proprio, add_noise=training)
        base = self.action_queries[None].expand(batch, -1, -1)
        base = (base + self.query_pos_enc[None].to(dtype)).to(dtype)
        base = base + self.proprio_gate.tanh() * self.proprio_encoder(proprio)
        flow_gate = self.flow_state_gate.tanh()

        def velocity(action, time):
            action = action.to(dtype)
            features = self.flow_features(action, time)
            queries = base + flow_gate * self.action_flow_input_proj(features.to(dtype))
            for block, (key, value) in zip(self.cross_attn_blocks, sparse_kv):
                queries = block(queries, key, value, kv_mask)
            return self.action_flow_output_proj(self.final_norm(queries))

        if training:
            target = gt_action.to(dtype)
            time = torch.rand(batch, 1, 1, device=proprio.device, dtype=dtype)
            time = self.fm_t_min + (self.fm_t_max - self.fm_t_min) * time
            prediction = velocity(time * target + (1 - time) * start.detach(), time)
            flow_loss = F.mse_loss(prediction, target - start.detach())
            anchor_loss = F.smooth_l1_loss(start, target.detach())
            return {
                "loss": flow_loss + self.x0_anchor_weight * anchor_loss,
                "action": start.detach() + prediction,
            }

        with torch.no_grad():
            action = start.detach()
            times = torch.linspace(
                0,
                1,
                self.num_inference_steps + 1,
                device=action.device,
                dtype=action.dtype,
            )
            for index in range(self.num_inference_steps):
                time = times[index].expand(batch, 1, 1)
                action = action + (times[index + 1] - times[index]) * velocity(
                    action, time
                ).to(action.dtype)
        return {"action": action}
