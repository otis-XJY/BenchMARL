#  Copyright (c) Meta Platforms, Inc. and affiliates.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
#

from __future__ import annotations

from dataclasses import dataclass, MISSING
from typing import Optional, Sequence, Type

import torch
from tensordict import TensorDictBase
from torch import nn

from benchmarl.models.common import Model, ModelConfig


def _make_norm_layer(
    norm_class: Optional[Type[nn.Module]],
    out_features: int,
    *,
    device,
    norm_kwargs: Optional[dict],
) -> Optional[nn.Module]:
    """Create a normalization layer for a vector feature tensor of size out_features.

    TorchRL's generic MLP builder cannot instantiate torch.nn.LayerNorm because it
    requires a normalized_shape positional argument. We handle this here so models
    can use LayerNorm via YAML configs.
    """
    if norm_class is None:
        return None
    norm_kwargs = {} if norm_kwargs is None else dict(norm_kwargs)
    if norm_class is nn.LayerNorm:
        return nn.LayerNorm(out_features, device=device, **norm_kwargs)
    # Heuristics for common norms that take num_features / num_channels.
    if norm_class is nn.BatchNorm1d:
        return nn.BatchNorm1d(out_features, device=device, **norm_kwargs)
    if norm_class is nn.GroupNorm:
        # Default to layernorm-like behavior if user didn't specify groups.
        num_groups = int(norm_kwargs.pop("num_groups", 1))
        return nn.GroupNorm(num_groups=num_groups, num_channels=out_features, device=device, **norm_kwargs)
    # Fallback: attempt to build with out_features as first arg.
    try:
        return norm_class(out_features, device=device, **norm_kwargs)
    except TypeError:
        # Last resort: try without out_features.
        return norm_class(device=device, **norm_kwargs)


def _make_mlp(
    in_features: int,
    out_features: int,
    *,
    num_cells: Sequence[int],
    layer_class: Type[nn.Module],
    activation_class: Type[nn.Module],
    activation_kwargs: Optional[dict],
    norm_class: Optional[Type[nn.Module]],
    norm_kwargs: Optional[dict],
    device,
) -> nn.Sequential:
    act_kwargs = {} if activation_kwargs is None else dict(activation_kwargs)
    layers: list[nn.Module] = []
    prev = in_features
    for h in list(num_cells):
        layers.append(layer_class(prev, h, device=device))
        norm = _make_norm_layer(norm_class, h, device=device, norm_kwargs=norm_kwargs)
        if norm is not None:
            layers.append(norm)
        layers.append(activation_class(**act_kwargs))
        prev = h
    layers.append(layer_class(prev, out_features, device=device))
    return nn.Sequential(*layers)


class Mlp(Model):
    """Multi layer perceptron model.

    Args:
        num_cells (int or Sequence[int], optional): number of cells of every layer in between the input and output. If
            an integer is provided, every layer will have the same number of cells. If an iterable is provided,
            the linear layers out_features will match the content of num_cells.
        layer_class (Type[nn.Module]): class to be used for the linear layers;
        activation_class (Type[nn.Module]): activation class to be used.
        activation_kwargs (dict, optional): kwargs to be used with the activation class;
        norm_class (Type, optional): normalization class, if any.
        norm_kwargs (dict, optional): kwargs to be used with the normalization layers;
        num_feature_dims: number of dimensions to be considered as features.

    """

    def __init__(
        self,
        **kwargs,
    ):
        self.num_feature_dims = kwargs.pop("num_feature_dims", 1)
        super().__init__(
            input_spec=kwargs.pop("input_spec"),
            output_spec=kwargs.pop("output_spec"),
            agent_group=kwargs.pop("agent_group"),
            input_has_agent_dim=kwargs.pop("input_has_agent_dim"),
            n_agents=kwargs.pop("n_agents"),
            centralised=kwargs.pop("centralised"),
            share_params=kwargs.pop("share_params"),
            device=kwargs.pop("device"),
            action_spec=kwargs.pop("action_spec"),
            model_index=kwargs.pop("model_index"),
            is_critic=kwargs.pop("is_critic"),
        )

        self.input_features = sum(
            [
                torch.prod(torch.tensor(spec.shape[-self.num_feature_dims :])).item()
                for spec in self.input_spec.values(True, True)
            ]
        )
        self.output_features = self.output_leaf_spec.shape[-1]

        # Build per-agent (or shared) MLPs locally so we can support norm layers that
        # require layer-size arguments (e.g. LayerNorm(normalized_shape)).
        num_cells = kwargs.pop("num_cells")
        layer_class = kwargs.pop("layer_class")
        activation_class = kwargs.pop("activation_class")
        activation_kwargs = kwargs.pop("activation_kwargs", None)
        norm_class = kwargs.pop("norm_class", None)
        norm_kwargs = kwargs.pop("norm_kwargs", None)

        if self.input_has_agent_dim:
            if self.centralised:
                # Centralised: each agent can condition on all agents' observations.
                in_f = int(self.input_features) * int(self.n_agents)
                out_f = int(self.output_features)
                self._net = _make_mlp(
                    in_f,
                    out_f,
                    num_cells=num_cells,
                    layer_class=layer_class,
                    activation_class=activation_class,
                    activation_kwargs=activation_kwargs,
                    norm_class=norm_class,
                    norm_kwargs=norm_kwargs,
                    device=self.device,
                )
            else:
                # Decentralised: one network per agent (or one shared).
                n_nets = self.n_agents if not self.share_params else 1
                self._nets = nn.ModuleList(
                    [
                        _make_mlp(
                            int(self.input_features),
                            int(self.output_features),
                            num_cells=num_cells,
                            layer_class=layer_class,
                            activation_class=activation_class,
                            activation_kwargs=activation_kwargs,
                            norm_class=norm_class,
                            norm_kwargs=norm_kwargs,
                            device=self.device,
                        )
                        for _ in range(n_nets)
                    ]
                )
        else:
            # No explicit agent dimension in input: build either shared or per-agent nets.
            n_nets = self.n_agents if not self.share_params else 1
            self._nets = nn.ModuleList(
                [
                    _make_mlp(
                        int(self.input_features),
                        int(self.output_features),
                        num_cells=num_cells,
                        layer_class=layer_class,
                        activation_class=activation_class,
                        activation_kwargs=activation_kwargs,
                        norm_class=norm_class,
                        norm_kwargs=norm_kwargs,
                        device=self.device,
                    )
                    for _ in range(n_nets)
                ]
            )

    def _perform_checks(self):
        super()._perform_checks()

        input_shape = None
        for input_key, input_spec in self.input_spec.items(True, True):
            if (
                self.input_has_agent_dim
                and len(input_spec.shape) == self.num_feature_dims + 1
            ) or (
                not self.input_has_agent_dim
                and len(input_spec.shape) == self.num_feature_dims
            ):
                if input_shape is None:
                    input_shape = input_spec.shape[: -self.num_feature_dims]
                else:
                    if input_spec.shape[: -self.num_feature_dims] != input_shape:
                        raise ValueError(
                            f"MLP inputs should all have the same shape up to the last {self.num_feature_dims} dimensions, got {self.input_spec}"
                        )
            else:
                raise ValueError(
                    f"MLP input value {input_key} from {self.input_spec} has an invalid shape, maybe you need a CNN or more feature dimensions?"
                )
        if self.input_has_agent_dim:
            if input_shape[-1] != self.n_agents:
                raise ValueError(
                    "If the MLP input has the agent dimension,"
                    f" the second to last spec dimension should be the number of agents, got {self.input_spec}"
                )
        if (
            self.output_has_agent_dim
            and self.output_leaf_spec.shape[-2] != self.n_agents
        ):
            raise ValueError(
                "If the MLP output has the agent dimension,"
                " the second to last spec dimension should be the number of agents"
            )

    def _forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        # Gather in_key and flatten the last self.num_feature_dims dimensions
        input = torch.cat(
            [
                torch.flatten(tensordict.get(in_key), start_dim=-self.num_feature_dims)
                for in_key in self.in_keys
            ],
            dim=-1,
        )

        # Has multi-agent input dimension
        if self.input_has_agent_dim:
            # input: [..., n_agents, input_features]
            if self.centralised:
                # Flatten agents into features. Output is shared (no agent dim) when share_params & centralised.
                x = input.flatten(start_dim=-2)  # [..., n_agents * input_features]
                res = self._net(x)
                if self.output_has_agent_dim:
                    # Expand to agent dimension if requested.
                    res = res.unsqueeze(-2).expand(*res.shape[:-1], self.n_agents, res.shape[-1])
            else:
                # Apply per-agent nets.
                xs = input.unbind(-2)  # n_agents tensors of shape [..., input_features]
                if self.share_params:
                    ys = [self._nets[0](x) for x in xs]
                else:
                    ys = [net(x) for net, x in zip(self._nets, xs)]
                res = torch.stack(ys, dim=-2)  # [..., n_agents, out_features]
                if not self.output_has_agent_dim:
                    # This case is unusual for decentralised nets; keep first agent for compatibility.
                    res = res[..., 0, :]

        # Does not have multi-agent input dimension
        else:
            if self.share_params:
                res = self._nets[0](input)
            else:
                res = torch.stack([net(input) for net in self._nets], dim=-2)

        tensordict.set(self.out_key, res)
        return tensordict


@dataclass
class MlpConfig(ModelConfig):
    """Dataclass config for a :class:`~benchmarl.models.Mlp`."""

    num_cells: Sequence[int] = MISSING
    layer_class: Type[nn.Module] = MISSING

    activation_class: Type[nn.Module] = MISSING
    activation_kwargs: Optional[dict] = None

    norm_class: Type[nn.Module] = None
    norm_kwargs: Optional[dict] = None

    num_feature_dims: int = 1

    @staticmethod
    def associated_class():
        return Mlp
