"""
Q-score Guided Drift Policy (main body inherents from 'driftql.py')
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


def _l2_norm(x, axis=-1, eps=1e-12):
    return jnp.sqrt(jnp.sum(x * x, axis=axis) + eps)


def _pairwise_l2(a, b, eps=1e-12):
    """Pairwise L2: a [N,F], b [M,F] -> [N,M]."""
    a2 = jnp.sum(a * a, axis=-1, keepdims=True)
    b2 = jnp.sum(b * b, axis=-1, keepdims=True)
    dist2 = a2 + b2.T - 2.0 * (a @ b.T)
    return jnp.sqrt(jnp.maximum(dist2, 0.0) + eps)


def _cfg_get(cfg, key, default):
    try:
        return cfg[key]
    except KeyError:
        return default


def _resolve_noise_dim(cfg, action_dim):
    noise_dim = int(_cfg_get(cfg, 'noise_dim', action_dim))
    if noise_dim <= 0:
        noise_dim = int(action_dim)
    return noise_dim


def _compute_drift(
        gen_a: jnp.ndarray,  # [Ngen, A] generated actions (= q samples)
        pos_a: jnp.ndarray,  # [Npos, A] dataset actions (= p samples)
        temp: float,
        kernel: str = 'laplace',  # "laplace" or "gaussian"
        dim_scale: bool = True,  # divide distances by sqrt(d_a)
        eps: float = 1e-12,
):
    """
    Compute the drift field for one state.

    Returns:
        V:          [Ngen, A] total drift = V_p - V_q
        V_attract:  [Ngen, A] attraction component V_p(x)
        V_repel:    [Ngen, A] repulsion component V_q(x)
    """
    Ngen, action_dim = gen_a.shape

    # Pairwise distances
    dist_pos = _pairwise_l2(gen_a, pos_a, eps=eps)  # [Ngen, Npos]
    dist_neg = _pairwise_l2(gen_a, gen_a, eps=eps)  # [Ngen, Ngen]

    # Self-mask: each sample cannot repel itself
    idx = jnp.arange(Ngen)
    dist_neg = dist_neg.at[idx, idx].set(1e6)

    if dim_scale:
        dim_factor = jnp.sqrt(jnp.asarray(action_dim, dtype=gen_a.dtype))
    else:
        dim_factor = 1.0

    # Kernel logits
    if kernel == 'gaussian':
        # Gaussian: k(x,y) = exp(-||x-y||^2 / 2tau^2)
        dist_pos_scaled = dist_pos / dim_factor
        dist_neg_scaled = dist_neg / dim_factor
        logit_pos = -(dist_pos_scaled ** 2) / (2.0 * temp * temp)
        logit_neg = -(dist_neg_scaled ** 2) / (2.0 * temp * temp)
    else:
        # Laplace: k(x,y) = exp(-||x-y|| / tau)
        logit_pos = -(dist_pos / dim_factor) / temp
        logit_neg = -(dist_neg / dim_factor) / temp

    # Separate softmax. V_p and V_q are independently normalized
    W_pos = jax.nn.softmax(logit_pos, axis=-1)  # [Ngen, Npos]
    W_neg = jax.nn.softmax(logit_neg, axis=-1)  # [Ngen, Ngen]

    disp_to_pos = pos_a[None, :, :] - gen_a[:, None, :]  # [Ngen, Npos, A]
    disp_to_neg = gen_a[None, :, :] - gen_a[:, None, :]  # [Ngen, Ngen, A]

    # V_{pi,k}(x) = sum_j w_j (y_j - x)
    V_attract = jnp.sum(W_pos[:, :, None] * disp_to_pos, axis=1)  # [Ngen, A]
    V_repel = jnp.sum(W_neg[:, :, None] * disp_to_neg, axis=1)  # [Ngen, A]

    V = V_attract - V_repel

    return V, V_attract, V_repel


def _compute_drift_batched(
        gen_a: jnp.ndarray,  # [B, Ngen, A]
        pos_a: jnp.ndarray,  # [B, Npos, A]
        temp: float,
        kernel: str = 'laplace',
        dim_scale: bool = True,
        drift_normalize: bool = False,
        eps: float = 1e-12,
):
    """
    Batched drift field computation.

    Returns:
        V:          [B, Ngen, A]
        V_attract:  [B, Ngen, A]
        V_repel:    [B, Ngen, A]
    """

    def per_item(gen_i, pos_i):
        V_i, Va_i, Vr_i = _compute_drift(
            gen_a=gen_i,
            pos_a=pos_i,
            temp=temp,
            kernel=kernel,
            dim_scale=dim_scale,
            eps=eps,
        )

        if drift_normalize:
            act_dim = gen_i.shape[-1]
            raw_sq = jnp.mean(jnp.sum(V_i * V_i, axis=-1)) / act_dim
            lam = jax.lax.stop_gradient(jnp.sqrt(raw_sq + eps))
            V_i = V_i / lam
            Va_i = Va_i / lam
            Vr_i = Vr_i / lam

        return V_i, Va_i, Vr_i

    return jax.vmap(per_item)(gen_a, pos_a)


class QGDPAgent(flax.struct.PyTreeNode):
    """
    Drift policy with Q-score guidance
    """

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def critic_loss(self, batch, grad_params, rng):
        rng, sample_rng = jax.random.split(rng)
        # Bellman target uses one stochastic actor sample, not best-of-N.
        next_actions = self.sample_actions(
            batch['next_observations'], seed=sample_rng, eval_bon=-1
        )
        next_qs = self.network.select('target_critic')(batch['next_observations'], actions=next_actions)

        if self.config['q_agg'] == 'min':
            next_q = next_qs.min(axis=0)
        else:
            next_q = next_qs.mean(axis=0)

        target_q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_q
        q = self.network.select('critic')(batch['observations'], actions=batch['actions'], params=grad_params)
        critic_loss = jnp.square(q - target_q).mean()

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
        }


    def actor_loss(self, batch, grad_params, rng):
        batch_size, action_dim = batch['actions'].shape
        # The 4-way split is kept so gen_rng keeps its old value; the other
        # keys are unused now that there is no subsampling / Q-loss.
        rng, gen_rng, _, _ = jax.random.split(rng, 4)

        # Generate the N drift samples once (with actor gradients flowing
        # through them) and share them between the BC drift term below and any
        # Q-guided drift term added later.
        noise_dim = _resolve_noise_dim(self.config, action_dim)
        Ngen = self.config['drift_ngen']
        obs_rep_gen = jnp.repeat(batch['observations'], repeats=Ngen, axis=0)
        gen_noises = jax.random.normal(gen_rng, (batch_size * Ngen, noise_dim))
        gen_raw = self.network.select('actor_bc_drift')(
            obs_rep_gen, gen_noises, params=grad_params
        )
        gen_a = jnp.clip(gen_raw.reshape(batch_size, Ngen, action_dim), -1.0, 1.0)

        ### Compute 'drifting_bc_loss'
        kernel = self.config['kernel']
        dim_scale = self.config['dim_scale']
        drift_normalize = self.config['drift_normalize']
        temp = self.config['drift_temp']
        eta = self.config['drift_eta']

        # `drift_batch_size` is assumed to equal `batch_size`: no subsampling,
        # so the BC term uses the full generated batch.
        # Positive actions: dataset actions for each state [B, 1, A]
        pos_a = jnp.clip(batch['actions'][:, None, :], -1.0, 1.0)

        # Compute drift field: Delta_{p,q}(x) = V_p(x) - V_q(x) for BC term
        V_bc, V_bc_attract, V_bc_repel = _compute_drift_batched(
            gen_a=gen_a,
            pos_a=pos_a,
            temp=temp,
            kernel=kernel,
            dim_scale=dim_scale,
            drift_normalize=drift_normalize,
            eps=self.config['drift_eps'],
        )

        bc_target = jax.lax.stop_gradient(jnp.clip(gen_a + eta * V_bc, -1.0, 1.0))
        bc_drift_loss = jnp.mean((gen_a - bc_target) ** 2)
        bc_attract_norm = jnp.mean(_l2_norm(V_bc_attract, axis=-1))
        bc_repel_norm = jnp.mean(_l2_norm(V_bc_repel, axis=-1))
        bc_drift_norm = jnp.mean(_l2_norm(V_bc, axis=-1))


        ### Compute 'drifting_pi_loss'

        # 1. construct better action candidates with Q-score $\nabla_a Q$
        #    tilde_a = gen_a + beta * normalize(grad_a Q(s, gen_a)),
        #    where normalize(.) divides each sample's gradient by its own L2
        #    norm over the action dimension.
        q_agg_cand = self.config['q_agg_actor']

        def _q_values(actions_flat):
            # `critic` is called without `params`, so critic params are
            # stop-grad; only the actions affect the output.
            qs = self.network.select('critic')(obs_rep_gen, actions=actions_flat)
            return qs.min(axis=0) if q_agg_cand == 'min' else qs.mean(axis=0)

        def _q_sum(actions_flat):
            q = _q_values(actions_flat)
            # (scalar to differentiate, per-sample Q values as aux)
            return q.sum(), q

        gen_flat = gen_a.reshape(batch_size * Ngen, action_dim)
        # q_grad: [B*Ngen, A] = grad_a Q(s, gen_a); q_vals: [B*Ngen] Q values.
        q_grad, q_vals = jax.grad(_q_sum, has_aux=True)(gen_flat)
        q_vals = q_vals.reshape(batch_size, Ngen)  # per generated sample
        # Keep the Q-score step a fixed direction: no second-order
        # differentiation through the actor params.
        q_grad = jax.lax.stop_gradient(q_grad)
        q_grad = q_grad / jnp.maximum(
            jnp.linalg.norm(q_grad, axis=-1, keepdims=True), 1e-8
        )
        q_grad = q_grad.reshape(batch_size, Ngen, action_dim)

        beta = self.config['q_beta']
        tilde_a = jnp.clip(gen_a + beta * q_grad, -1.0, 1.0)  # [B, Ngen, A]

        # 2. only contain actions that truly are improved: for the same state
        #    and generated sample index, keep whichever of gen_a / tilde_a has
        #    the higher Q value.
        tilde_flat = tilde_a.reshape(batch_size * Ngen, action_dim)
        # Same observations as gen_a: obs_rep_gen.
        q_vals_tilde = _q_values(tilde_flat).reshape(batch_size, Ngen)  # [B, Ngen]
        keep_tilde = q_vals_tilde > q_vals  # [B, Ngen]; ties keep gen_a
        pi_pos_a = jnp.where(keep_tilde[..., None], tilde_a, gen_a)  # [B, Ngen, A]
        # Positives are fixed targets for the drift loss (no actor gradient).
        pi_pos_a = jax.lax.stop_gradient(pi_pos_a)

        
        # Compute drift field: Delta_{p,q}(x) = V_p(x) - V_q(x) for PI term
        V_pi, V_pi_attract, V_pi_repel = _compute_drift_batched(
            gen_a=gen_a,
            pos_a=pi_pos_a,
            temp=temp,
            kernel=kernel,
            dim_scale=dim_scale,
            drift_normalize=drift_normalize,
            eps=self.config['drift_eps'],
        )

        pi_target = jax.lax.stop_gradient(jnp.clip(gen_a + eta * V_pi, -1.0, 1.0))
        pi_drift_loss = jnp.mean((gen_a - pi_target) ** 2)
        pi_attract_norm = jnp.mean(_l2_norm(V_pi_attract, axis=-1))
        pi_repel_norm = jnp.mean(_l2_norm(V_pi_repel, axis=-1))
        pi_drift_norm = jnp.mean(_l2_norm(V_pi, axis=-1))

        # total drifting actor loss
        actor_loss = (1. - self.config['alpha']) * bc_drift_loss + self.config['alpha'] * pi_drift_loss

        info = {
            'actor_loss': actor_loss,
            'bc_drift_loss': bc_drift_loss,
            'bc_drift_norm': bc_drift_norm,
            'bc_drift_attract_norm': bc_attract_norm,
            'bc_drift_repel_norm': bc_repel_norm,
            'pi_drift_loss': pi_drift_loss,
            'pi_drift_norm': pi_drift_norm,
            'pi_drift_attract_norm': pi_attract_norm,
            'pi_drift_repel_norm': pi_repel_norm,
            # Fraction of pi_pos_a entries that were updated by the Q-gradient
            # (the rest stay at the original gen_a action).
            'pi_improved_ratio': jnp.mean(keep_tilde.astype(jnp.float32)),
        }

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
        if self.config['q_agg_actor'] == 'min':
            return qs.min(axis=0)
        return qs.mean(axis=0)

    def _select_best_bon_action(self, actions, q_values):
        indices = jnp.argmax(q_values, axis=-1)
        bshape = indices.shape
        indices = indices.reshape(-1)
        bsize = len(indices)
        return jnp.reshape(actions, (-1, actions.shape[-2], actions.shape[-1]))[
            jnp.arange(bsize), indices, :
        ].reshape(bshape + (actions.shape[-1],))

    @partial(jax.jit, static_argnames=('eval_bon',))
    def sample_actions(self, observations, seed=None, temperature=1.0, eval_bon=None):
        """Sample actions from the one-step actor.

        ``eval_bon > 0`` draws that many candidates per state and returns the
        highest-Q one (evaluation). ``eval_bon <= 0`` returns a single
        stochastic sample (Bellman target, online interaction). ``None`` uses
        ``self.config['eval_bon']``.
        """
        del temperature  # Kept for the project-wide sample_actions interface.
        if seed is None:
            seed = jax.random.PRNGKey(0)

        n = self.config['eval_bon'] if eval_bon is None else int(eval_bon)
        action_dim = self.config['action_dim']
        noise_dim = _resolve_noise_dim(self.config, action_dim)
        batch_dims = observations.shape[: -len(self.config['ob_dims'])]

        if n > 0:
            seed, noise_rng = jax.random.split(seed)
            noises = jax.random.normal(
                noise_rng, (*batch_dims, n, noise_dim)
            )
            obs_rep = jnp.repeat(observations[..., None, :], n, axis=-2)
            actions = self.network.select('actor_bc_drift')(obs_rep, noises)
            actions = jnp.clip(actions, -1.0, 1.0)
            actions = jnp.where(jnp.isnan(actions), 0.0, actions)
            q = self._score_actions(obs_rep, actions)
            return self._select_best_bon_action(actions, q)

        action_seed, _ = jax.random.split(seed)
        noises = jax.random.normal(action_seed, (*batch_dims, noise_dim))
        raw_actions = self.network.select('actor_bc_drift')(observations, noises)
        actions = jnp.clip(raw_actions, -1.0, 1.0)
        return jnp.where(jnp.isnan(actions), 0.0, actions)

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ob_dims = ex_observations.shape[1:]
        action_dim = ex_actions.shape[-1]
        noise_dim = _resolve_noise_dim(config, action_dim)
        ex_noises = jnp.zeros((*ex_actions.shape[:-1], noise_dim), dtype=ex_actions.dtype)

        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['critic'] = encoder_module()
            encoders['actor_bc_drift'] = encoder_module()

        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=2,
            encoder=encoders.get('critic'),
        )

        actor_bc_drift_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
            encoder=encoders.get('actor_bc_drift'),
        )

        network_info = dict(
            critic=(critic_def, (ex_observations, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, ex_actions)),
            actor_bc_drift=(actor_bc_drift_def, (ex_observations, ex_noises)),
        )

        if encoders.get('actor_bc_drift') is not None:
            network_info['actor_bc_drift_encoder'] = (
                encoders.get('actor_bc_drift'),
                (ex_observations,),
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
        config['noise_dim'] = noise_dim

        # Normalize the optional drift / Q-guidance config values once, with
        # the same defaults and casts that used to be applied on every loss
        # call. This lets the loss functions index `self.config[key]` directly.
        config['kernel'] = str(_cfg_get(config, 'kernel', 'laplace'))
        config['dim_scale'] = bool(_cfg_get(config, 'dim_scale', True))
        config['drift_normalize'] = bool(_cfg_get(config, 'drift_normalize', False))
        config['drift_temp'] = float(_cfg_get(config, 'drift_temp', 0.2))
        config['drift_eta'] = float(_cfg_get(config, 'drift_eta', 1.0))
        config['drift_ngen'] = int(_cfg_get(config, 'drift_ngen', 32))
        config['drift_batch_size'] = int(_cfg_get(config, 'drift_batch_size', 256))
        config['drift_eps'] = float(_cfg_get(config, 'drift_eps', 1e-12))
        config['q_beta'] = float(_cfg_get(config, 'q_beta', 0.01))
        config['q_agg_actor'] = str(
            _cfg_get(config, 'q_agg_actor', _cfg_get(config, 'q_agg', 'min'))
        )
        config['eval_bon'] = int(_cfg_get(config, 'eval_bon', 8))

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='qgdp',
            ob_dims=ml_collections.config_dict.placeholder(list),
            action_dim=ml_collections.config_dict.placeholder(int),
            lr=3e-4,
            batch_size=256,
            actor_hidden_dims=(512, 512, 512, 512),
            value_hidden_dims=(512, 512, 512, 512),
            noise_dim=0,  # defaults to action_dim when <= 0
            layer_norm=True,
            actor_layer_norm=False,
            discount=0.99,
            tau=0.005,  # Polyak target update rate
            q_agg='min',  # "min" or "mean" for critic target
            q_agg_actor='mean',  # "min" or "mean" for actor Q-loss
            q_beta=0.01,  # beta: step size of the Q-gradient candidate update.
            alpha=0.1,  # balance weight between two drift loss
            # Evaluation action sampling: eval_bon > 0 -> best-of-N with that
            # many candidates; eval_bon <= 0 -> single stochastic sample.
            eval_bon=8,
            # Drift field
            kernel='laplace',  # "laplace" or "gaussian"
            drift_temp=0.2,  # kernel temperature
            dim_scale=True,  # divide distances by sqrt(d_a) before applying temp
            drift_ngen=32,  # number of generated samples per state
            drift_eta=1.0,  # drift step size eta
            drift_normalize=False,  # keep raw magnitude unless explicitly enabled
            drift_batch_size=256,  # assumed equal to batch_size (no subsampling)
            drift_eps=1e-12,
            encoder=ml_collections.config_dict.placeholder(str),
        )
    )
    return config
