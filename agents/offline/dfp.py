"""Drift Field Policy (DFP).

Port of the reference implementation (DFP/agents/drift.py and
DFP/utils/drift_loss.py) adapted to this project's single-step transition
interface and network utilities.

Core idea
---------
The policy is a one-step pushforward map ``a = f_theta(s, z)`` with ``z ~ N(0, I)``.
Given a batch of states, we draw ``gen_per_label`` generated actions per state
and apply the drifting-field loss:

    targets = [generated (stop-grad), fixed negatives, positives]
    V_pos(x) = sum_{y+} softmax(-d(x, y+)) * (y+ - x)
    V_neg(x) = sum_{y-} softmax(-d(x, y-)) * (y- - x)
    F(x) = V_pos(x) - V_neg(x)

Distances are divided by ``sqrt(action_dim)`` (``dim_scale``, matching
DriftQL) before applying the kernel.  The kernel is either ``laplace``
(exp(-d/tau)) or ``gaussian`` (exp(-d^2 / (2 tau^2))) with ``tau = R``.
The positive part attracts generated actions toward dataset/high-Q actions
while the implicit negative part (the generated samples themselves) repels
them from each other, yielding a multimodal one-step policy.  The resulting
goal ``x + F(x)`` is detached and the actor regresses onto it (Wasserstein
gradient flow / drifting field).

For offline learning we use the same Q-selection mechanism as the reference
implementation's online actor loss (``_actor_loss_online``): draw N candidate
actions, score them with the (stop-gradient) critic, and use the top-a as the
positive samples of the drift field.  Selecting and distilling top-Q samples is
a best-of-N style policy improvement, so no separate differentiable Q-loss term
is needed (``q_alpha`` is intentionally absent).  The dataset action is kept as
a second drift target to anchor the policy to the data.
"""

import copy
from functools import partial
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.encoders import encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import ActorVectorField, Value


def _cfg_get(cfg, key, default):
    try:
        return cfg[key]
    except KeyError:
        return default


def _pairwise_l2(a, b, eps=1e-8):
    """Pairwise L2 distance: [N, F] x [M, F] -> [N, M]."""
    a2 = jnp.sum(a * a, axis=-1, keepdims=True)
    b2 = jnp.sum(b * b, axis=-1, keepdims=True)
    dist2 = a2 + b2.T - 2.0 * (a @ b.T)
    return jnp.sqrt(jnp.maximum(dist2, 0.0) + eps)


def _compute_drift_force(
    gen,
    targets,
    targets_w,
    dist,
    scale,
    self_mask,
    split_idx,
    R,
    plus_only,
    kernel='laplace',
    dim_scale=True,
):
    """Drift force for a single state (DriftQL-style kernel-weighted field).

    For generated samples ``x`` and targets split into negatives ``y-`` and
    positives ``y+``:

        V_pos(x) = sum_{y+} softmax(-d(x, y+) / tau) * (y+ - x)
        V_neg(x) = sum_{y-} softmax(-d(x, y-) / tau) * (y- - x)
        F(x)     = V_pos(x) - V_neg(x)

    Each side is normalized independently, so attraction and repulsion have
    comparable magnitude.  Following DriftQL, distances are divided by
    ``sqrt(action_dim)`` when ``dim_scale`` is True.  ``tau = R`` and the
    kernel is either ``laplace`` (exp(-d/tau)) or ``gaussian``
    (exp(-d^2 / (2 tau^2))).

    Args:
        gen: [C_g, S] generated actions (one state).
        targets: [C, S] concatenated negatives (first) and positives (last).
        targets_w: [C] per-target weights (multiply the softmax weights).
        dist: [C_g, C] precomputed pairwise distances (unscaled).
        scale: scalar mean distance, used only for the coordinate scaling κ.
        self_mask: [C_g, C] 1 on self-interactions (all zeros when unused).
        split_idx: column where the positives start; negatives are [0, split_idx).
        R: kernel temperature.
        plus_only: drop the repulsive force.
        kernel: "laplace" or "gaussian".
        dim_scale: divide distances by sqrt(action_dim) before the kernel.

    Returns:
        force: [C_g, S] raw drift force in scaled coordinates.
        f_norm: scalar mean squared force.
    """
    # Shapes below are per-state (the batch axis is vmapped away):
    #   C_g = generated samples, C = targets (negatives + positives), S = action_dim.
    S = gen.shape[-1]  # action_dim (scalar)
    scale_inputs = jnp.clip(scale / jnp.sqrt(S), a_min=1e-3)  # scalar
    gen_scaled = gen / scale_inputs  # [C_g, S]
    targets_scaled = targets / scale_inputs  # [C, S]

    # DriftQL convention: normalize distances by sqrt(action_dim), then apply
    # the kernel; self-interactions are pushed far away.
    dim_factor = jnp.sqrt(jnp.asarray(S, dtype=gen.dtype)) if dim_scale else 1.0
    dist_normed = dist / dim_factor + self_mask * 100.0  # [C_g, C]
    tau = R  # kernel temperature on the dimension-normalized distance

    if kernel == 'gaussian':
        # k(x, y) = exp(-||x-y||^2 / (2 tau^2))
        logits = -0.5 * (dist_normed / tau) ** 2  # [C_g, C]
    elif kernel == 'laplace':
        # k(x, y) = exp(-||x-y|| / tau)
        logits = -dist_normed / tau  # [C_g, C]
    else:
        raise ValueError(f'Unsupported drift kernel: {kernel!r}')

    # Attraction to positives: softmax over the positive columns.
    logits_pos = logits[:, split_idx:]  # [C_g, C_p]
    w_pos = targets_w[split_idx:]  # [C_p]
    W_pos = jax.nn.softmax(logits_pos, axis=-1) * w_pos[None, :]  # [C_g, C_p]
    disp_pos = targets_scaled[split_idx:][None, :, :] - gen_scaled[:, None, :]  # [C_g, C_p, S]
    V_attract = jnp.sum(W_pos[:, :, None] * disp_pos, axis=1)  # [C_g, S]

    # Repulsion from negatives: softmax over the negative columns.
    force = V_attract
    if split_idx > 0 and not plus_only:
        logits_neg = logits[:, :split_idx]  # [C_g, C_neg]
        w_neg = targets_w[:split_idx]  # [C_neg]
        W_neg = jax.nn.softmax(logits_neg, axis=-1) * w_neg[None, :]  # [C_g, C_neg]
        disp_neg = targets_scaled[:split_idx][None, :, :] - gen_scaled[:, None, :]  # [C_g, C_neg, S]
        V_repel = jnp.sum(W_neg[:, :, None] * disp_neg, axis=1)  # [C_g, S]
        force = V_attract - V_repel

    return force, jnp.mean(force ** 2)  # [C_g, S], scalar


@partial(
    jax.jit,
    static_argnames=('R', 'plus_only', 'use_neg_only', 'kernel', 'dim_scale'),
)
def drift_loss(
    gen,
    fixed_pos,
    fixed_neg=None,
    weight_gen=None,
    weight_pos=None,
    weight_neg=None,
    R=0.1,
    plus_only=False,
    use_neg_only=False,
    kernel='laplace',
    dim_scale=True,
):
    """Drifting-field loss.

    The force is the DriftQL-style kernel-weighted field
    ``V_pos(x) - V_neg(x)``; see ``_compute_drift_force``.  The resulting
    goal ``x + F(x)`` is detached and ``gen`` regresses onto it.

    Args:
        gen: [B, C_g, S] generated samples (gradients flow through this).
        fixed_pos: [B, C_p, S] positive (dataset) samples.
        fixed_neg: [B, C_n, S] optional explicit negative samples.
        weight_gen: [B, C_g] optional weights for generated samples.
        weight_pos: [B, C_p] optional weights for positive samples.
        weight_neg: [B, C_n] optional weights for negative samples.
        R: Kernel temperature; distances are dimension-normalized first.
        plus_only: Drop the repulsive (negative) force.
        use_neg_only: Use only ``fixed_neg`` as negatives; generated samples are
            not treated as implicit negatives.
        kernel: "laplace" (exp(-d/tau)) or "gaussian" (exp(-d^2/(2 tau^2))).
        dim_scale: Divide distances by sqrt(action_dim) before the kernel
            (DriftQL convention).

    Returns:
        loss: [B] per-state regression loss onto the detached drift goal.
        info: Dict with the distance scale and the force norm.
    """
    # 1. Defaults & casting.
    # Shapes:
    #   B   = batch size (states),
    #   C_g = generated samples per state,
    #   C_p = positive (dataset) samples per state,
    #   C_n = explicit negative samples per state,
    #   S   = action_dim,
    #   C   = targets per state (C_g + C_p + C_n, or C_p + C_n in neg-only mode).
    B, C_g, S = gen.shape  # gen: [B, C_g, S]
    C_p = fixed_pos.shape[1]  # fixed_pos: [B, C_p, S]

    if fixed_neg is None:
        fixed_neg = jnp.zeros_like(gen[:, :0, :])  # [B, 0, S]
    C_n = fixed_neg.shape[1]  # 0 when there are no explicit negatives

    if weight_gen is None:
        weight_gen = jnp.ones_like(gen[:, :, 0])  # [B, C_g]
    if weight_pos is None:
        weight_pos = jnp.ones_like(fixed_pos[:, :, 0])  # [B, C_p]
    if weight_neg is None:
        weight_neg = jnp.ones_like(fixed_neg[:, :, 0])  # [B, C_n]

    gen = gen.astype(jnp.float32)
    fixed_pos = fixed_pos.astype(jnp.float32)
    fixed_neg = fixed_neg.astype(jnp.float32)
    weight_gen = weight_gen.astype(jnp.float32)
    weight_pos = weight_pos.astype(jnp.float32)
    weight_neg = weight_neg.astype(jnp.float32)

    old_gen = jax.lax.stop_gradient(gen)  # [B, C_g, S]
    if use_neg_only:
        targets = jnp.concatenate([fixed_neg, fixed_pos], axis=1)  # [B, C_n + C_p, S]
        targets_w = jnp.concatenate([weight_neg, weight_pos], axis=1)  # [B, C_n + C_p]
    else:
        # [B, C_g + C_n + C_p, S]
        targets = jnp.concatenate([old_gen, fixed_neg, fixed_pos], axis=1)
        # [B, C_g + C_n + C_p]
        targets_w = jnp.concatenate([weight_gen, weight_neg, weight_pos], axis=1)

    # 2. Global distance scale (mean pairwise distance to the targets).
    dist = jax.vmap(_pairwise_l2)(old_gen, targets)  # [B, C_g, C]
    # Weighted mean over all [B, C_g, C] distances, normalized by the weights.
    scale = (dist * targets_w[:, None, :]).mean() / targets_w.mean()  # scalar

    # Suppress self-interaction when generated samples are implicit negatives.
    n_targets = targets.shape[1]  # C
    if use_neg_only:
        self_mask = jnp.zeros((C_g, n_targets), dtype=jnp.float32)  # [C_g, C]
    else:
        # Identity block on the generated columns, zeros on negatives/positives.
        self_mask = jnp.pad(
            jnp.eye(C_g, dtype=jnp.float32), ((0, 0), (0, C_n + C_p))
        )  # [C_g, C]
    # Column index where the positives start: [0, split_idx) are negatives.
    split_idx = C_n if use_neg_only else C_g + C_n  # int

    # 3. Per-state raw drift force at the single temperature R.
    force, f_norm = jax.vmap(
        _compute_drift_force,
        in_axes=(0, 0, 0, 0, None, None, None, None, None, None, None),
    )(
        old_gen, targets, targets_w, dist, scale, self_mask, split_idx, R,
        plus_only, kernel, dim_scale,
    )
    # force: [B, C_g, S], f_norm: scalar (mean squared force over the batch).

    # 4. Normalize the force by its global RMS and detach the resulting goal.
    scale_inputs = jnp.clip(scale / jnp.sqrt(S), a_min=1e-3)  # scalar
    force_scale = jnp.sqrt(jnp.clip(f_norm.mean(), a_min=1e-8))  # scalar
    goal_scaled = jax.lax.stop_gradient(
        old_gen / scale_inputs + force / force_scale
    )  # [B, C_g, S]

    # 5. Regress the differentiable samples onto the detached goal.
    gen_scaled = gen / scale_inputs  # [B, C_g, S]
    # Mean over (sample, action) -> one regression loss per state.
    loss = jnp.mean((gen_scaled - goal_scaled) ** 2, axis=(-1, -2))  # [B]
    info = {'scale': scale, 'loss': f_norm.mean()}

    return loss, info


class DFPAgent(flax.struct.PyTreeNode):
    """Drift Field Policy agent with a one-step actor and Q-learning."""

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def _get_bon_samples(self):
        """Number of candidate actions for evaluation-time best-of-N."""
        n = _cfg_get(self.config, 'eval_bon', -1)
        if n is None or n <= 0:
            n = _cfg_get(self.config, 'actor_num_samples', 16)
        return int(n)

    def critic_loss(self, batch, grad_params, rng):
        """Standard TD critic loss with next actions from the one-step actor.

        The Bellman target uses a single stochastic sample of the current
        actor (``use_bon=False``), not best-of-N selection.
        """
        rng, sample_rng = jax.random.split(rng)
        next_actions = self.sample_actions(
            batch['next_observations'], seed=sample_rng, use_bon=False
        )
        next_qs = self.network.select('target_critic')(
            batch['next_observations'], actions=next_actions
        )

        next_q = next_qs.min(axis=0)

        target_q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_q
        q = self.network.select('critic')(
            batch['observations'], actions=batch['actions'], params=grad_params
        )

        # no-op from original code
        # valid = batch['valid'] if 'valid' in batch else jnp.ones_like(target_q)
        # critic_loss = (jnp.square(q - target_q) * valid).mean()
        critic_loss = (jnp.square(q - target_q)).mean()

        info = {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'tgt_q_mean': next_q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
        }
        return critic_loss, info

    def actor_loss(self, batch, grad_params, rng):
        """Drift-field actor loss with Q-selected positive samples.

        The critic is only used to *select* candidates (stop-gradient); there is
        no differentiable Q-loss term.  This mirrors ``_actor_loss_online`` in
        the reference DFP implementation and applies it to the offline stage.
        """
        batch_actions = batch['actions']
        batch_size, action_dim = batch_actions.shape
        obs = batch['observations']
        rng, sel_rng, drift_rng = jax.random.split(rng, 3)

        R = float(_cfg_get(self.config, 'drift_temp', 0.1))
        kernel = str(_cfg_get(self.config, 'drift_kernel', 'laplace'))
        dim_scale = bool(_cfg_get(self.config, 'drift_dim_scale', True))
        plus_only = bool(_cfg_get(self.config, 'drift_plus_only', False))
        use_neg_only = bool(_cfg_get(self.config, 'drift_use_neg_only', False))

        # Phase 2 samples: the differentiable drift term.  The Q-selected
        # positives and the dataset anchor are both distilled onto these.
        gen_per_label = int(_cfg_get(self.config, 'gen_per_label', 8))
        obs_rep_gen = jnp.repeat(obs, gen_per_label, axis=0)
        drift_noises = jax.random.normal(
            drift_rng, (batch_size * gen_per_label, action_dim)
        )
        gen_acts = self.network.select('actor_drift')(
            obs_rep_gen, drift_noises, params=grad_params
        )
        gen_acts = jnp.clip(gen_acts, -1.0, 1.0)
        gen_samples = gen_acts.reshape(batch_size, gen_per_label, action_dim)

        dataset_pos = jnp.expand_dims(batch_actions, axis=1) # (bs, 1, act_dim)

        # Score N candidates with the critic and take the top-a as positives
        # (optionally the bottom-b as explicit negatives).  The critic is
        # stop-gradient: selection only.
        n = int(_cfg_get(self.config, 'q_select_n', 16))
        a = int(_cfg_get(self.config, 'q_select_pos', 4))
        b = int(_cfg_get(self.config, 'q_select_neg', 0))
        a = max(1, min(a, n))
        b = max(0, min(b, n - a))

        obs_rep_sel = jnp.repeat(obs, n, axis=0)
        sel_noises = jax.random.normal(sel_rng, (batch_size * n, action_dim))
        sel_acts = self.network.select('actor_drift')(obs_rep_sel, sel_noises)
        sel_acts = jnp.clip(sel_acts, -1.0, 1.0)
        sel_pool = jax.lax.stop_gradient(
            sel_acts.reshape(batch_size, n, action_dim)
        )

        qs_sel = self.network.select('critic')(obs_rep_sel, actions=sel_acts)
        if self.config['q_agg'] == 'min':
            q_sel = qs_sel.min(axis=0)
        else:
            q_sel = qs_sel.mean(axis=0)
        cand_qs = jax.lax.stop_gradient(q_sel.reshape(batch_size, n))

        sorted_idx = jnp.argsort(cand_qs, axis=-1)
        pos_idx = sorted_idx[:, -a:]
        pos_acts = jnp.take_along_axis(sel_pool, pos_idx[..., None], axis=1)
        if b > 0:
            neg_idx = sorted_idx[:, :b]
            neg_acts = jnp.take_along_axis(sel_pool, neg_idx[..., None], axis=1)
        else:
            neg_acts = None

        # Guide the policy towards the higher-value region, similar with policy improvement
        drift_pos, drift_info_pos = drift_loss(
            gen=gen_samples,
            fixed_pos=pos_acts,
            fixed_neg=neg_acts,
            R=R,
            plus_only=plus_only,
            use_neg_only=use_neg_only,
            kernel=kernel,
            dim_scale=dim_scale,
        )

        alpha_pos = _cfg_get(self.config, 'alpha_pos', None)
        alpha_pos = (
            float(self.config['alpha']) if alpha_pos is None else float(alpha_pos)
        )
        actor_drift_loss_pos = alpha_pos * drift_pos.mean()

        # Offline Data anchor (BC): prevent the selected positives from pulling the
        # policy off the data manifold.  Reuses gen_samples (no extra pass).
        drift_tgt, drift_info_tgt = drift_loss(
            gen=gen_samples,
            fixed_pos=dataset_pos,
            R=R,
            plus_only=plus_only,
            kernel=kernel,
            dim_scale=dim_scale,
        )
        alpha_target = _cfg_get(self.config, 'alpha_target', None)
        alpha_target = (
            float(self.config['alpha'])
            if alpha_target is None
            else float(alpha_target)
        )
        actor_drift_loss_tgt = alpha_target * drift_tgt.mean()
        drift_scale_tgt = drift_info_tgt.get('scale', 0.0)

        extra_info = {
            'q_pos_mean': jnp.take_along_axis(cand_qs, pos_idx, axis=1).mean(),
            'q_sel_mean': cand_qs.mean(),
        }

        actor_drift_loss = actor_drift_loss_pos + actor_drift_loss_tgt
        actor_loss = actor_drift_loss

        info = {
            'actor_loss': actor_loss,
            'actor_drift_loss': actor_drift_loss,
            'actor_drift_loss_pos': actor_drift_loss_pos,
            'actor_drift_loss_tgt': actor_drift_loss_tgt,
            'drift_scale_pos': drift_info_pos.get('scale', 0.0),
            'drift_scale_tgt': drift_scale_tgt,
            **extra_info,
        }
        for key, val in drift_info_pos.items():
            if key.startswith('loss'):
                info[f'drift_pos_{key}'] = val
        for key, val in drift_info_tgt.items():
            if key.startswith('loss'):
                info[f'drift_tgt_{key}'] = val
        return actor_loss, info

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        info = {}
        rng = rng if rng is not None else self.rng
        rng, actor_rng, critic_rng = jax.random.split(rng, 3)

        critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v

        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        loss = critic_loss + actor_loss
        return loss, info

    def target_update(self, network, module_name):
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @jax.jit
    def update(self, batch):
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'critic')
        return self.replace(network=new_network, rng=new_rng), info

    def _score_actions(self, observations, actions):
        qs = self.network.select('critic')(observations, actions=actions)
        if self.config['q_agg'] == 'mean':
            return qs.mean(axis=0)
        return qs.min(axis=0)

    def _select_best_bon_action(self, actions, q_values):
        indices = jnp.argmax(q_values, axis=-1)
        bshape = indices.shape
        indices = indices.reshape(-1)
        bsize = len(indices)
        return jnp.reshape(actions, (-1, actions.shape[-2], actions.shape[-1]))[
            jnp.arange(bsize), indices, :
        ].reshape(bshape + (actions.shape[-1],))

    @partial(jax.jit, static_argnames=('use_bon',))
    def sample_actions(self, observations, seed=None, temperature=1.0, use_bon=True):
        """Sample actions from the one-step actor.

        With ``use_bon=True`` (default) this draws ``eval_bon`` candidate
        actions per state and returns the highest-value one according to the
        critic.  Evaluation uses this path.  Pass ``use_bon=False`` for a
        single stochastic sample, which is what the Bellman target and online
        interaction use.

        Args:
            observations: Observations.
            seed: PRNG key (defaults to ``PRNGKey(0)``).
            temperature: Ignored; kept for the project-wide interface.
            use_bon: Whether to apply best-of-N action selection.

        Returns:
            Actions with shape ``(*batch_dims, action_dim)``.
        """
        del temperature  # Kept for the project-wide sample_actions interface.
        if seed is None:
            seed = jax.random.PRNGKey(0)

        action_dim = self.config['action_dim']
        batch_dims = observations.shape[: -len(self.config['ob_dims'])]

        if use_bon:
            num_samples = self._get_bon_samples()
            seed, init_noise_rng = jax.random.split(seed)
            noises = jax.random.normal(
                init_noise_rng, (*batch_dims, num_samples, action_dim)
            )
            obs_rep = jnp.repeat(observations[..., None, :], num_samples, axis=-2)
            actions = self.network.select('actor_drift')(obs_rep, noises)
            actions = jnp.clip(actions, -1.0, 1.0)
            actions = jnp.where(jnp.isnan(actions), 0.0, actions)

            q = self._score_actions(obs_rep, actions)
            return self._select_best_bon_action(actions, q)

        noises = jax.random.normal(seed, (*batch_dims, action_dim))
        actions = self.network.select('actor_drift')(observations, noises)
        actions = jnp.clip(actions, -1.0, 1.0)
        return jnp.where(jnp.isnan(actions), 0.0, actions)

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ob_dims = ex_observations.shape[1:]
        action_dim = ex_actions.shape[-1]

        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['critic'] = encoder_module()
            encoders['actor_drift'] = encoder_module()

        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=_cfg_get(config, 'num_qs', 2),
            encoder=encoders.get('critic'),
        )
        actor_drift_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
            encoder=encoders.get('actor_drift'),
        )

        network_info = dict(
            critic=(critic_def, (ex_observations, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, ex_actions)),
            actor_drift=(actor_drift_def, (ex_observations, ex_actions)),
        )

        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network.params
        params['modules_target_critic'] = params['modules_critic']

        config['ob_dims'] = ob_dims
        config['action_dim'] = action_dim
        if _cfg_get(config, 'actor_num_samples', None) is None:
            config['actor_num_samples'] = 16

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='dfp',
            ob_dims=ml_collections.config_dict.placeholder(list),
            action_dim=ml_collections.config_dict.placeholder(int),
            lr=3e-4,
            batch_size=256,
            actor_hidden_dims=(512, 512, 512, 512),
            value_hidden_dims=(512, 512, 512, 512),
            layer_norm=True,
            actor_layer_norm=False,
            discount=0.99,
            tau=0.005,
            q_agg='min',  # "mean" or "min"
            num_qs=2,
            # Drift-field loss.
            gen_per_label=8,  # Generated samples per state for the drift loss.
            drift_temp=0.1,  # Kernel temperature R (distances are dimension-normalized first).
            drift_kernel='laplace',  # "laplace" (exp(-d/tau)) or "gaussian" (exp(-d^2/2tau^2)).
            drift_dim_scale=True,  # Divide distances by sqrt(action_dim), as in DriftQL.
            alpha=1.0,  # Fallback weight for alpha_pos / alpha_target.
            # Q-selection of positive drift targets (no differentiable Q loss).
            q_select_n=16,  # N: candidate actions scored by the critic.
            q_select_pos=4,  # a: top-Q candidates used as positives.
            q_select_neg=0,  # b: bottom-Q candidates used as explicit negatives.
            alpha_pos=0.5,  # Weight for the Q-selected positive drift loss.
            alpha_target=1.0,  # Weight for the dataset-anchor drift loss.
            drift_plus_only=False,  # Drop the repulsive force when True.
            drift_use_neg_only=False,  # Use only fixed_neg as negatives.
            # Action sampling. Evaluation uses best-of-N (the top-value of
            # `eval_bon` candidates), while Bellman targets and online
            # interaction use a single stochastic sample.
            actor_num_samples=8,
            eval_bon=-1,  # <= 0 falls back to actor_num_samples.
            encoder=ml_collections.config_dict.placeholder(str),
        )
    )
    return config
