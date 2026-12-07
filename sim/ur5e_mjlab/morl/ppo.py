"""Multi-head PPO for vector rewards (fixed weights + preference conditioning).

This subclasses the *installed* rsl_rl PPO instead of the older vendored
`ActorCritic` API. The scalar reward path is left untouched for the
runner/logger; the per-objective vector arrives through
`extras["reward_vec"]`.

Two modes:

- fixed weights (step 2): `use_preferences=False`, `reward_weights` is a
  constant preference vector;
- preference-conditioned (step 3): `use_preferences=True`, `λ` is read from
  the last three actor-observation dims per sample and turned into
  `w_c = λ_c^p / Σ λ_c^p`.

`use_pcgrad=True` replaces the single weighted-advantage surrogate with
per-head surrogates whose actor gradients are projected and summed
(docs/RECORD.md §27.4). Value loss stays unweighted and is added with a separate
backward pass.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.extensions import resolve_rnd_config, resolve_symmetry_config
from rsl_rl.models import MLPModel
from rsl_rl.utils import resolve_callable, resolve_obs_groups

from morl.storage import MultiHeadRolloutStorage


def _zero_last_linear(mlp: nn.Module) -> None:
  """Zero the last `nn.Linear` (weight and bias) of an MLP container."""
  for module in reversed(list(mlp.modules())):
    if isinstance(module, nn.Linear):
      nn.init.zeros_(module.weight)
      nn.init.zeros_(module.bias)
      return
  raise ValueError("MLP has no nn.Linear layer to zero")


class ResidualMLP(nn.Module):
  """`base(x) + max_delta * tanh(delta(x))` with a frozen `base`.

  Used to turn a behaviour-cloned actor into `π = π_BC + Δ`. `delta` is a
  copy of the BC MLP with its last layer zeroed, so the policy is exactly BC
  at initialisation. The `tanh` bound puts a hard trust region on how far the
  action mean may drift from BC, which directly targets the catastrophic
  collapse seen when fine-tuning the BC actor directly.
  """

  def __init__(self, base: nn.Module, delta: nn.Module, max_delta: float) -> None:
    super().__init__()
    if max_delta <= 0.0:
      raise ValueError(f"max_delta must be positive, got {max_delta}")
    self.base = base
    self.delta = delta
    self.register_buffer("max_delta", torch.tensor(float(max_delta)))
    for param in self.base.parameters():
      param.requires_grad_(False)
    _zero_last_linear(self.delta)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.base(x) + self.max_delta * torch.tanh(self.delta(x))


class MultiHeadPPO(PPO):
  """PPO with a per-objective critic and weighted per-head advantages.

  `reward_weights` is the fixed `w` vector (step 2). With
  `use_preferences=True` the algorithm instead reads per-episode `λ` from the
  last observation dims. `use_pcgrad=True` projects per-head actor gradients.
  """

  def __init__(
    self,
    actor: MLPModel,
    critic: MLPModel,
    storage: MultiHeadRolloutStorage,
    reward_component_names: list[str] | tuple[str, ...] | None = None,
    reward_component_task_rew: list[str] | tuple[str, ...] | None = None,
    reward_weights: list[float] | tuple[float, ...] | torch.Tensor | None = None,
    use_preferences: bool = False,
    preference_power: float = 1.0,
    use_pcgrad: bool = False,
    pcgrad_full: bool = False,
    **kwargs,
  ) -> None:
    super().__init__(actor, critic, storage, **kwargs)
    if not isinstance(storage, MultiHeadRolloutStorage):
      raise TypeError("MultiHeadPPO requires MultiHeadRolloutStorage")

    num_components = storage.num_components
    names = tuple(reward_component_names or ("success", "energy", "smooth"))
    if len(names) != num_components:
      raise ValueError(f"got {len(names)} names for {num_components} components")
    self.reward_component_names = list(names)
    self.reward_component_task_rew = list(reward_component_task_rew or ("success",))
    unknown = set(self.reward_component_task_rew) - set(self.reward_component_names)
    if unknown:
      raise ValueError(f"task components not in names: {sorted(unknown)}")

    if reward_weights is None:
      weights = torch.full((num_components,), 1.0 / num_components, device=self.device)
    else:
      weights = torch.as_tensor(reward_weights, dtype=torch.float32, device=self.device)
    if weights.numel() != num_components:
      raise ValueError(f"reward_weights has {weights.numel()} entries; need {num_components}")
    if (weights < 0).any() or weights.sum() <= 0:
      raise ValueError("reward_weights must be non-negative and sum to > 0")
    self.reward_weights = weights / weights.sum()

    self.use_preferences = bool(use_preferences)
    self.preference_power = float(preference_power)
    if self.preference_power <= 0:
      raise ValueError(f"preference_power must be positive, got {preference_power}")

    self.use_pcgrad = bool(use_pcgrad)
    self.pcgrad_full = bool(pcgrad_full)
    # Optional frozen-BC anchor. `set_bc_anchor` fills these after the runner
    # has loaded the BC actor; coefficient 0 means no anchor.
    self.bc_actor: nn.Module | None = None
    self.bc_coef = 0.0

    # Number of remaining updates that train only the critic. Used to warm up
    # the value heads before the actor starts moving.
    self.critic_warmup_remaining = 0

    self.explained_variance: dict[str, float] = {n: 0.0 for n in self.reward_component_names}

  @torch.no_grad()
  def set_bc_anchor(self, coef: float) -> None:
    """Freeze a copy of the current actor as an action-mean anchor.

    PPO finetuning from a behaviour-cloned actor can erase a narrow success
    basin within tens of updates even at tiny learning rates. The anchor adds
    ``coef * MSE(mean, bc_mean)`` to the actor loss, so trade-off learning is
    possible without drifting the reach behaviour away.
    """
    if coef < 0.0:
      raise ValueError(f"bc anchor coefficient must be >= 0, got {coef}")
    self.bc_coef = float(coef)
    if self.bc_coef == 0.0:
      self.bc_actor = None
      return
    self.bc_actor = copy.deepcopy(self.actor)
    self.bc_actor.eval()
    for param in self.bc_actor.parameters():
      param.requires_grad_(False)

  @torch.no_grad()
  def freeze_log_std(self) -> None:
    """Freeze the learned action-noise parameter during BC finetuning.

    The BC actor's state-independent `std` is part of the narrow success basin;
    letting PPO increase it early adds exploration noise that can erase the
    reach behaviour. The mean is still trainable.
    """
    std_param = getattr(getattr(self.actor, "distribution", None), "std_param", None)
    if std_param is None:
      raise AttributeError("actor distribution has no std_param to freeze")
    std_param.requires_grad_(False)

  def set_critic_warmup(self, iterations: int) -> None:
    """Train only the value heads for the next `iterations` updates."""
    if iterations < 0:
      raise ValueError(f"critic warmup must be >= 0, got {iterations}")
    self.critic_warmup_remaining = int(iterations)

  @torch.no_grad()
  def enable_residual(self, max_delta: float) -> None:
    """Convert the current actor into a bounded residual policy.

    The existing MLP (typically BC-initialised) becomes a frozen base and a
    zero-initialised copy becomes a trainable `Δ`. At initialisation the
    policy mean is exactly BC. `max_delta` bounds `|Δ|` per action dimension
    in action units (rad for joint targets).
    """
    if self.actor is not self._raw_actor:
      raise RuntimeError("enable_residual must run before torch.compile()")
    actor = self._raw_actor
    base = actor.mlp
    delta = copy.deepcopy(base)
    residual = ResidualMLP(base, delta, max_delta).to(self.device)
    actor.mlp = residual

    # The optimizer was built from the old module tree, so register the new
    # residual parameters explicitly. The frozen base stays in the optimizer
    # but receives no gradients.
    for group in self.optimizer.param_groups:
      group["params"] = [p for p in group["params"] if p.requires_grad]
    self.optimizer.add_param_group(
      {
        "params": [p for p in delta.parameters() if p.requires_grad],
        "lr": self.learning_rate,
      }
    )
    trainable = sum(p.numel() for p in delta.parameters() if p.requires_grad)
    print(f"Residual actor:  max_delta={max_delta} rad, delta params={trainable}")

  @torch.no_grad()
  def _apply_pcgrad(
    self, objective_grads: list[list[torch.Tensor]]
  ) -> list[torch.Tensor]:
    """Project conflicting per-head gradients and sum them (docs/RECORD.md §27.4).

    Mirrors the vendored GCR-PPO implementation: `success` is a task head and
    `energy`/`smooth` are penalty heads by default, so penalties are projected
    against task heads only. `pcgrad_full=True` treats every head as a task.
    """
    num_objectives = len(objective_grads)
    eps = 1e-8
    flat_grads = torch.stack(
      [torch.cat([g.flatten() for g in grad_list]) for grad_list in objective_grads]
    )
    device = flat_grads.device
    projected = flat_grads.clone()

    is_task = torch.tensor(
      [name in self.reward_component_task_rew for name in self.reward_component_names],
      device=device,
      dtype=torch.bool,
    )
    if self.pcgrad_full:
      is_task = torch.ones_like(is_task)

    for i in torch.randperm(num_objectives, device=device).tolist():
      gi = projected[i]
      for j in torch.randperm(num_objectives, device=device).tolist():
        if j == i:
          continue
        if is_task[i] and not is_task[j]:
          continue
        if not is_task[i] and not is_task[j]:
          continue
        gj = projected[j]
        dot = torch.dot(gi, gj)
        nt2 = torch.dot(gj, gj)
        if dot < 0.0 and nt2 > 1e-12:
          gi = gi - (dot / (nt2 + eps)) * gj
      projected[i] = gi

    combined_flat = projected.sum(dim=0)
    combined: list[torch.Tensor] = []
    start = 0
    for grad in objective_grads[0]:
      numel = grad.numel()
      combined.append(combined_flat[start : start + numel].view_as(grad))
      start += numel
    return combined

  def _batch_weights(self, batch) -> torch.Tensor:
    """Per-sample component weights, shape `[B, C]`.

    With `use_preferences`, λ is the last `C` actor-observation dims (the
    `PreferenceCommand` term) and `w_c = λ_c^p / Σ_c λ_c^p`. Otherwise the
    fixed `reward_weights` are broadcast to the batch.
    """
    if not self.use_preferences:
      return self.reward_weights.unsqueeze(0).expand(batch.advantages.shape[0], -1)

    num_components = self.storage.num_components
    obs = batch.observations["actor"]
    if obs.shape[-1] < num_components:
      raise ValueError(
        f"use_preferences=True needs at least {num_components} actor dims, got {obs.shape[-1]}"
      )
    lam = obs[:, -num_components:].clamp_min(0.0)
    lam_sum = lam.sum(-1, keepdim=True)
    if (lam_sum <= 0).any():
      raise ValueError("preference λ must have a positive row sum")
    lam = lam / lam_sum
    weights = lam.pow(self.preference_power)
    return weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)

  def process_env_step(
    self, obs, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
  ) -> None:
    """Record one vector-reward transition and bootstrap timeouts per head."""
    if self.rnd is not None:
      raise NotImplementedError("RND is not supported by MultiHeadPPO yet")
    if "reward_vec" not in extras:
      raise KeyError("MultiHeadPPO requires extras['reward_vec'] from MoVecEnvWrapper")

    self.actor.update_normalization(obs)
    self.critic.update_normalization(obs)

    reward_vec = extras["reward_vec"].to(self.device).clone()
    expected = (self.storage.num_envs, self.storage.num_components)
    if tuple(reward_vec.shape) != expected:
      raise ValueError(f"reward_vec shape {tuple(reward_vec.shape)} != {expected}")

    self.transition.rewards = reward_vec
    self.transition.dones = dones
    if "time_outs" in extras:
      self.transition.rewards = self.transition.rewards + self.gamma * self.transition.values * (
        extras["time_outs"].unsqueeze(-1).to(self.device)
      )

    self.storage.add_transition(self.transition)
    self.transition.clear()
    self.actor.reset(dones)
    self.critic.reset(dones)

  def compute_returns(self, obs) -> None:
    """Per-component GAE, matching the stock scalar loop with `[E,C]` tensors."""
    if self.actor.is_recurrent or self.critic.is_recurrent:
      raise NotImplementedError("MultiHeadPPO does not support recurrent policies yet")

    st = self.storage
    critic_hidden_state = self.critic.get_hidden_state()
    last_values = self.critic(obs).detach()
    self.critic.reset(hidden_state=critic_hidden_state)

    advantage = torch.zeros_like(last_values)
    for step in reversed(range(st.num_transitions_per_env)):
      next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
      next_is_not_terminal = 1.0 - st.dones[step].float()
      delta = st.rewards[step] + next_is_not_terminal * self.gamma * next_values - st.values[step]
      advantage = delta + next_is_not_terminal * self.gamma * self.lam * advantage
      st.returns[step] = advantage + st.values[step]
    st.advantages = st.returns - st.values

    # Normalise each head over the whole rollout (stock rsl_rl behaviour when
    # per-minibatch normalisation is off). Per-minibatch normalisation is
    # noisier at small batch sizes, so it is opt-in.
    if not self.normalize_advantage_per_mini_batch:
      adv = st.advantages
      mean = adv.mean(dim=(0, 1), keepdim=True)
      std = adv.std(dim=(0, 1), keepdim=True)
      st.advantages = (adv - mean) / (std + 1e-8)

    # Per-head explained variance, logged once per rollout.
    for i, name in enumerate(self.reward_component_names):
      returns = st.returns[..., i]
      values = st.values[..., i]
      var_r = returns.var(unbiased=False)
      ev = 1.0 - (returns - values).var(unbiased=False) / (var_r + 1e-8)
      self.explained_variance[name] = float(ev)

  def update(self) -> dict[str, float]:
    """One PPO update, optionally with PCGrad and per-sample λ."""
    if self.rnd is not None or self.symmetry is not None:
      raise NotImplementedError("MultiHeadPPO does not support RND or symmetry yet")

    mean_value_loss = 0.0
    mean_surrogate_loss = 0.0
    mean_entropy = 0.0
    warming_up = self.critic_warmup_remaining > 0
    value_loss_components = torch.zeros(
      self.storage.num_components, device=self.device
    )

    generator = self.storage.mini_batch_generator(
      self.num_mini_batches, self.num_learning_epochs
    )
    for batch in generator:
      original_batch_size = batch.observations.batch_size[0]

      self.actor(
        batch.observations,
        masks=batch.masks,
        hidden_state=batch.hidden_states[0],
        stochastic_output=True,
      )
      actions_log_prob = self.actor.get_output_log_prob(batch.actions)
      values = self.critic(
        batch.observations,
        masks=batch.masks,
        hidden_state=batch.hidden_states[1],
      )
      distribution_params = tuple(
        p[:original_batch_size] for p in self.actor.output_distribution_params
      )
      entropy = self.actor.output_entropy[:original_batch_size]

      bc_mse = torch.zeros((), device=self.device)
      if self.bc_actor is not None:
        with torch.no_grad():
          self.bc_actor(
            batch.observations,
            masks=batch.masks,
            hidden_state=batch.hidden_states[0],
            stochastic_output=True,
          )
          bc_mean = self.bc_actor.output_distribution_params[0][:original_batch_size]
        bc_mse = (distribution_params[0] - bc_mean).pow(2).mean()

      if self.desired_kl is not None and self.schedule == "adaptive":
        with torch.inference_mode():
          kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)
          kl_mean = torch.mean(kl)
          if self.is_multi_gpu:
            torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
            kl_mean /= self.gpu_world_size
          if self.gpu_global_rank == 0:
            if kl_mean > self.desired_kl * 2.0:
              self.learning_rate = max(1e-5, self.learning_rate / 1.5)
            elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
              self.learning_rate = min(1e-2, self.learning_rate * 1.5)
          if self.is_multi_gpu:
            lr_tensor = torch.tensor(self.learning_rate, device=self.device)
            torch.distributed.broadcast(lr_tensor, src=0)
            self.learning_rate = lr_tensor.item()
          for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.learning_rate

      # Per-head normalisation (unless already done over the rollout), then
      # the preference weighting and kappa.
      # docs/RECORD.md §27.3: Â_c = (A_c-μ_c)/σ_c; A = Σ_c w_c Â_c; Ã = A/std(A).
      adv = batch.advantages
      if self.normalize_advantage_per_mini_batch:
        adv_norm = (adv - adv.mean(dim=0, keepdim=True)) / (
          adv.std(dim=0, keepdim=True) + 1e-8
        )
      else:
        adv_norm = adv
      weights = self._batch_weights(batch)
      weighted_adv = (adv_norm * weights).sum(dim=-1)
      kappa = 1.0 / (weighted_adv.std() + 1e-8)

      ratio = torch.exp(
        torch.squeeze(actions_log_prob) - torch.squeeze(batch.old_actions_log_prob)
      )

      # Value loss is unweighted by λ: every head regresses its own return.
      # Sum heads then average the batch, matching the vendored GCR-PPO.
      if self.use_clipped_value_loss:
        value_clipped = batch.values + (values - batch.values).clamp(
          -self.clip_param, self.clip_param
        )
        value_losses = (values - batch.returns).pow(2)
        value_losses_clipped = (value_clipped - batch.returns).pow(2)
        value_loss = torch.max(
          value_losses.sum(-1), value_losses_clipped.sum(-1)
        ).mean()
        component_value_loss = torch.max(value_losses, value_losses_clipped).mean(dim=0)
      else:
        value_losses = (values - batch.returns).pow(2)
        value_loss = value_losses.sum(-1).mean()
        component_value_loss = value_losses.mean(dim=0)

      self.optimizer.zero_grad()
      surrogate_loss = torch.zeros((), device=self.device)
      if warming_up:
        # Critic-only warmup: keep the (BC) actor exactly fixed while the
        # value heads learn the return scale.
        (self.value_loss_coef * value_loss).backward()
      elif self.use_pcgrad:
        # Per-head loss L_c = mean(w_c κ · surrogate(Â_c)), then project the
        # actor gradients and sum (docs/RECORD.md §27.3 item 6 / §27.4).
        surrogate = -adv_norm * ratio.unsqueeze(-1)
        surrogate_clipped = -adv_norm * torch.clamp(
          ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
        ).unsqueeze(-1)
        component_surrogate_losses = (
          torch.max(surrogate, surrogate_clipped) * weights * kappa
        ).mean(dim=0)
        surrogate_loss = component_surrogate_losses.sum()

        actor_params = [p for p in self.actor.parameters() if p.requires_grad]
        component_grads: list[list[torch.Tensor]] = []
        for component in range(self.storage.num_components):
          grads = torch.autograd.grad(
            component_surrogate_losses[component],
            actor_params,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
          )
          component_grads.append(
            [
              g if g is not None else torch.zeros_like(p)
              for g, p in zip(grads, actor_params)
            ]
          )
        for param, grad in zip(actor_params, self._apply_pcgrad(component_grads)):
          param.grad = grad
        (self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()
         + self.bc_coef * bc_mse).backward()
      else:
        # Without PCGrad: one clipped surrogate on the weighted advantage.
        scaled_adv = kappa * weighted_adv
        surrogate = -torch.squeeze(scaled_adv) * ratio
        surrogate_clipped = -torch.squeeze(scaled_adv) * torch.clamp(
          ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
        )
        surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
        loss = (
          surrogate_loss
          + self.value_loss_coef * value_loss
          - self.entropy_coef * entropy.mean()
          + self.bc_coef * bc_mse
        )
        loss.backward()

      if self.is_multi_gpu:
        self.reduce_parameters()
      nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
      nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
      self.optimizer.step()

      mean_value_loss += value_loss.item()
      mean_surrogate_loss += surrogate_loss.item()
      mean_entropy += entropy.mean().item()
      value_loss_components += component_value_loss.detach()

    num_updates = self.num_learning_epochs * self.num_mini_batches
    if self.critic_warmup_remaining > 0:
      self.critic_warmup_remaining -= 1
    loss_dict = {
      "value": mean_value_loss / num_updates,
      "surrogate": mean_surrogate_loss / num_updates,
      "entropy": mean_entropy / num_updates,
      "critic_warmup": float(warming_up),
    }
    for i, name in enumerate(self.reward_component_names):
      loss_dict[f"value_{name}"] = float(value_loss_components[i] / num_updates)
      loss_dict[f"explained_variance_{name}"] = self.explained_variance[name]

    self.storage.clear()
    return loss_dict

  @staticmethod
  def construct_algorithm(
    obs, env: VecEnv, cfg: dict, device: str
  ) -> "MultiHeadPPO":
    """Build actor, 3-head critic, vector storage, and the algorithm.

    Mirrors the installed `PPO.construct_algorithm`, with the critic output
    width and storage buffers widened to the number of reward components.
    """
    alg_class: type[MultiHeadPPO] = resolve_callable(cfg["algorithm"].pop("class_name"))
    actor_class: type[MLPModel] = resolve_callable(cfg["actor"].pop("class_name"))
    critic_class: type[MLPModel] = resolve_callable(cfg["critic"].pop("class_name"))

    default_sets = ["actor", "critic"]
    if "rnd_cfg" in cfg["algorithm"] and cfg["algorithm"]["rnd_cfg"] is not None:
      default_sets.append("rnd_state")
    cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets)
    cfg["algorithm"] = resolve_rnd_config(cfg["algorithm"], obs, cfg["obs_groups"], env)
    cfg["algorithm"] = resolve_symmetry_config(cfg["algorithm"], env)

    names = tuple(getattr(env, "reward_component_names", ("success", "energy", "smooth")))
    task_names = tuple(getattr(env, "reward_component_task_rew", ("success",)))
    num_components = len(names)
    reward_weights = cfg["algorithm"].pop("reward_weights", None)

    actor: MLPModel = actor_class(
      obs, cfg["obs_groups"], "actor", env.num_actions, **cfg["actor"]
    ).to(device)
    print(f"Actor Model: {actor}")
    if cfg["algorithm"].pop("share_cnn_encoders", None):
      cfg["critic"]["cnns"] = actor.cnns
    critic: MLPModel = critic_class(
      obs, cfg["obs_groups"], "critic", num_components, **cfg["critic"]
    ).to(device)
    print(f"Critic Model: {critic}")

    storage = MultiHeadRolloutStorage(
      "rl",
      env.num_envs,
      cfg["num_steps_per_env"],
      obs,
      [env.num_actions],
      num_components=num_components,
      device=device,
    )
    alg: MultiHeadPPO = alg_class(
      actor,
      critic,
      storage,
      device=device,
      reward_component_names=names,
      reward_component_task_rew=task_names,
      reward_weights=reward_weights,
      **cfg["algorithm"],
      multi_gpu_cfg=cfg["multi_gpu"],
    )
    alg.compile(cfg.get("torch_compile_mode"))
    return alg
