# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

import torch

class Anyflow2CurvatureHead(torch.nn.Module):
    """Global raw-time triangular bases, averaged over model time, with [B, F, Q] queries."""

    def __init__(self, base_proj: torch.nn.Linear, num_horizon_basis: int, shift: float, num_train_timesteps: int = 1000):
        super().__init__()
        if shift <= 0:
            raise ValueError('AnyFlow2 basis shift must be positive.')
        self.shift = float(shift)
        self.fuse_projection = True
        self.num_train_timesteps = num_train_timesteps
        self.in_features = base_proj.in_features
        self.out_features = base_proj.out_features
        self.num_horizon_basis = num_horizon_basis

        self.basis_proj = torch.nn.Linear(
            base_proj.in_features,
            base_proj.out_features * num_horizon_basis,
            bias=base_proj.bias is not None,
            dtype=base_proj.weight.dtype,
            device=base_proj.weight.device,
        )
        with torch.no_grad():
            self.basis_proj.weight.copy_(base_proj.weight.detach().repeat(num_horizon_basis, 1))
            if base_proj.bias is not None:
                self.basis_proj.bias.copy_(base_proj.bias.detach().repeat(num_horizon_basis))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        missing_basis = prefix + 'basis_proj.weight' not in state_dict
        if missing_basis and prefix + 'weight' in state_dict:
            state_dict[prefix + 'basis_proj.weight'] = state_dict[prefix + 'weight'].detach().repeat(self.num_horizon_basis, 1)
            if self.basis_proj.bias is not None and prefix + 'bias' in state_dict:
                state_dict[prefix + 'basis_proj.bias'] = state_dict[prefix + 'bias'].detach().repeat(self.num_horizon_basis)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        for key in (prefix + 'weight', prefix + 'bias'):
            if key in unexpected_keys:
                unexpected_keys.remove(key)

    def _horizon_weights(self, value: torch.Tensor):
        value = value.float()
        if self.num_horizon_basis == 1:
            return torch.ones(*value.shape, 1, device=value.device, dtype=value.dtype)

        centers = torch.linspace(0.0, 1.0, self.num_horizon_basis, device=value.device, dtype=value.dtype)
        return (1.0 - (value.unsqueeze(-1) - centers).abs() * (self.num_horizon_basis - 1)).clamp_min(0.0)

    def _raw_time(self, model_time):
        # Wan model time is sigma(raw_time) * num_train_timesteps.
        sigma = model_time.double() / self.num_train_timesteps
        return sigma / (self.shift - (self.shift - 1) * sigma)

    def _coefficients(self, query_timesteps, query_r_timesteps):
        qa, qb = torch.broadcast_tensors(self._raw_time(query_timesteps), self._raw_time(query_r_timesteps))
        start, end = 1 - qa, 1 - qb
        eps = 1e-5
        in_range = (start >= -eps) & (start <= 1 + eps) & (end >= -eps) & (end <= 1 + eps) & (start <= end + eps)
        if not torch.all(in_range):
            raise ValueError('Query intervals must follow descending raw time within [0, 1].')
        start, end = start.clamp(0, 1), end.clamp(0, 1)
        point_coeffs = self._horizon_weights(start)
        if self.num_horizon_basis == 1:
            return point_coeffs

        spacing = 1.0 / (self.num_horizon_basis - 1)
        centers = torch.linspace(0, 1, self.num_horizon_basis, device=start.device, dtype=start.dtype)
        k = self.shift - 1

        def integrate_segment(left, right, slope, value_at_left):
            length = (right - left).clamp_min(0)
            z_left = 1 + k * (1 - left)
            z_right = z_left - k * length
            mass = self.shift * length / (z_left * z_right)
            beta = k * length / z_left
            # Exact weighted mean position within this segment. Its series avoids
            # cancellation near beta=0 and includes the shift=1 limit.
            small = beta.abs() < 1e-3
            safe_beta = torch.where(small, torch.full_like(beta, 0.5), beta)
            fraction = (safe_beta + (1 - safe_beta) * torch.log1p(-safe_beta)) / safe_beta.square()
            fraction = torch.where(small, 0.5 + beta / 6 + beta.square() / 12 + beta.pow(3) / 20, fraction)
            return mass * (value_at_left + slope * length * fraction)

        # Integrate each linear half of each basis against the positive sigma interval measure.
        left = torch.maximum(start[..., None], centers - spacing)
        right = torch.minimum(end[..., None], centers)
        rising = integrate_segment(left, right, 1 / spacing, 1 + (left - centers) / spacing)
        left = torch.maximum(start[..., None], centers)
        right = torch.minimum(end[..., None], centers + spacing)
        falling = integrate_segment(left, right, -1 / spacing, 1 - (left - centers) / spacing)

        interval = end - start
        z_start = 1 + k * (1 - start)
        z_end = 1 + k * (1 - end)
        delta = self.shift * interval / (z_start * z_end)
        safe_delta = torch.where(delta == 0, torch.ones_like(delta), delta)
        avg_coeffs = (rising + falling) / safe_delta[..., None]
        return torch.where((interval < 1e-6)[..., None], point_coeffs.double(), avg_coeffs).float()

    def forward(
        self,
        hidden_states,
        timestep=None,
        r_timestep=None,
        query_timesteps=None,
        query_r_timesteps=None,
    ):
        if r_timestep is None:
            raise ValueError('Anyflow2CurvatureHead requires r_timestep.')

        assert timestep.ndim == 2 and r_timestep.ndim == 2
        has_explicit_query = query_timesteps is not None
        timestep = timestep[:, :, None]
        r_timestep = r_timestep[:, :, None]
        if query_timesteps is None:
            query_timesteps = timestep
            query_r_timesteps = r_timestep
        else:
            assert query_timesteps.ndim == 3 and query_r_timesteps.ndim == 3

        _, _, query_timesteps, query_r_timesteps = torch.broadcast_tensors(timestep, r_timestep, query_timesteps, query_r_timesteps)
        coeffs = self._coefficients(query_timesteps, query_r_timesteps)
        # SVOR uses a single time grid per sample. Mix the K projections
        # before applying them to N tokens, avoiding [B,N,K,D] activations.
        # Keep the original implementation for frame-specific time grids.
        if self.fuse_projection and coeffs.shape[1] == 1:
            batch, tokens, _ = hidden_states.shape
            mix = coeffs[:, 0].expand(batch, -1, -1)
            queries = mix.shape[1]
            proj = self.basis_proj
            weight = mix.to(proj.weight.dtype) @ proj.weight.flatten().view(self.num_horizon_basis, -1)
            weight = weight.reshape(batch, queries * self.out_features, self.in_features)
            output = torch.bmm(hidden_states, weight.transpose(1, 2))
            if proj.bias is not None:
                bias = mix.to(proj.bias.dtype) @ proj.bias.view(self.num_horizon_basis, -1)
                output = output + bias.reshape(batch, 1, -1).to(output.dtype)
            output = output.view(batch, tokens, queries, self.out_features).transpose(1, 2).contiguous()
            return output if has_explicit_query else output[:, 0]

        basis_outputs = self.basis_proj(hidden_states)
        basis_outputs = basis_outputs.reshape(hidden_states.shape[0], hidden_states.shape[1], self.num_horizon_basis, -1)

        if hidden_states.shape[1] % coeffs.shape[1] != 0:
            raise ValueError(f'Cannot expand {coeffs.shape[1]} query coefficients to {hidden_states.shape[1]} hidden tokens.')
        coeffs = coeffs.repeat_interleave(hidden_states.shape[1] // coeffs.shape[1], dim=1)
        head_outputs = torch.einsum('bnkd,bnqk->bqnd', basis_outputs, coeffs.to(basis_outputs.dtype)).contiguous()
        if not has_explicit_query:
            head_outputs = head_outputs[:, 0]
        return head_outputs
