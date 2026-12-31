"""Online RL training entry point.

The offline counterpart lives in ``main_offline_rl.py``. This script:
  - creates a train/eval online-RL environment (DMControl and MuJoCo are
    implemented in ``make_online_env``; other online env families can be
    added there),
  - fills a replay buffer with online transitions,
  - updates the agent on replay batches after a random warm-up phase,
  - periodically evaluates with ``utils/evaluation.evaluate``.

Example (DMControl state-based):
    MUJOCO_GL=egl python main_online_rl.py \
        --agent=agents/online/qgdp.py \
        --env_name=cheetah-run \
        --online_steps=1000000 \
        --start_training=5000 \
        --eval_interval=10000

DMControl rendering/videos require a headless GL backend, e.g.
``MUJOCO_GL=egl``.
"""

import json
import os
import random
import time
from collections import deque

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import numpy as np
import tqdm
# import wandb
from absl import app, flags
from ml_collections import config_flags

from agents import online_agents
from utils.datasets import ReplayBuffer
from utils.evaluation import flatten
from utils.flax_utils import restore_agent, save_agent
from utils.log_utils import CsvLogger, get_flag_dict

FLAGS = flags.FLAGS

flags.DEFINE_string('run_group', 'Debug', 'Run group.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string(
    'env_type', 'dmc',
    'Online env family: "dmc" or "mujoco". Add other online RL env families '
    'as branches in make_online_env.',
)
flags.DEFINE_string('env_name', 'cheetah-run', 'Environment name.')
flags.DEFINE_string('save_dir', 'drift_logs/', 'Save directory.')
flags.DEFINE_string(
    'cfg_name',
    'default/',
    'Config name used in the save path. May be a str.format template over the '
    'agent config fields and {seed}/{env_name}.',
)
flags.DEFINE_string('restore_path', None, 'Restore path.')
flags.DEFINE_integer('restore_epoch', None, 'Restore epoch.')

flags.DEFINE_integer('online_steps', 1000000, 'Number of online env steps.')
flags.DEFINE_integer('start_training', 5000, 'Random warm-up steps before updates.')
flags.DEFINE_integer('utd_ratio', 1, 'Gradient updates per environment step.')
flags.DEFINE_integer('buffer_size', 1000000, 'Replay buffer size.')
flags.DEFINE_float('expl_noise', 0.0, 'Gaussian action noise added during online interaction.')

flags.DEFINE_integer('log_interval', 10000, 'Logging interval (env steps).')
flags.DEFINE_integer('eval_interval', 10000, 'Evaluation interval (env steps).')
flags.DEFINE_integer('save_interval', 100000, 'Saving interval (env steps).')
flags.DEFINE_integer('eval_episodes', 10, 'Number of evaluation episodes.')
flags.DEFINE_integer(
    'num_eval_envs', 10,
    'Number of parallel evaluation environments (SyncVectorEnv).',
)
flags.DEFINE_integer('video_episodes', 0, 'Number of evaluation video episodes.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')

# DMControl options.
flags.DEFINE_integer('frame_skip', 1, 'Raw DMControl steps per agent step.')
flags.DEFINE_integer('frame_stack', None, 'Observation frame stack (DMControl defaults to 1).')
flags.DEFINE_integer('horizon', 1000, 'DMControl raw env-step horizon.')
flags.DEFINE_bool('visual', False, 'Use RGB observations for DMControl.')
flags.DEFINE_integer('image_size', 84, 'DMControl render size.')
flags.DEFINE_integer('dmc_camera', 0, 'DMControl camera id (quadruped uses 2).')

# MuJoCo options.
flags.DEFINE_integer(
    'mujoco_max_episode_steps', None,
    'Optional episode length for gymnasium MuJoCo tasks (default: gym default).',
)

config_flags.DEFINE_config_file(
    'agent', 'agents/online/qgdp.py', lock_config=False
)


def resolve_cfg_name(flags):
    """Expand ``--cfg_name`` if it is a ``str.format`` template."""
    name = flags.cfg_name
    if '{' not in name:
        return name

    values = dict(flags.agent)
    values.update(seed=flags.seed, env_name=flags.env_name)
    try:
        name = name.format(**values)
    except KeyError as e:
        raise ValueError(
            f'Unknown key {e} in --cfg_name={flags.cfg_name!r}. '
            f'Available keys: {sorted(values)}'
        ) from e

    parts = name.replace(os.sep, '/').replace(' ', '').split('/')
    return '_'.join(part for part in parts if part)


def make_online_env(env_name, seed, env_type):
    """Create the single training env and the parallel vector eval env.

    ``env_type`` selects the online RL environment family. DMControl and
    MuJoCo are implemented; other online env families should be added as
    additional branches here. The returned ``eval_env`` is a SyncVectorEnv
    with ``FLAGS.num_eval_envs`` parallel eval envs.
    """
    if env_type == 'dmc':
        from envs.dmc_utils import make_dmc_env

        frame_stack = 1 if FLAGS.frame_stack is None else FLAGS.frame_stack
        env, eval_env, _, _ = make_dmc_env(
            env_name,
            seed=seed,
            eval_seed=seed + 1000,
            frame_skip=FLAGS.frame_skip,
            frame_stack=frame_stack,
            horizon=FLAGS.horizon,
            visual=FLAGS.visual,
            image_size=FLAGS.image_size,
            camera=FLAGS.dmc_camera,
            monitor=True,
            num_eval_envs=FLAGS.num_eval_envs,
        )
        return env, eval_env

    if env_type == 'mujoco':
        from envs.mujoco_utils import make_mujoco_env

        env, eval_env, _, _ = make_mujoco_env(
            env_name,
            seed=seed,
            eval_seed=seed + 1000,
            max_episode_steps=FLAGS.mujoco_max_episode_steps,
            num_eval_envs=FLAGS.num_eval_envs,
        )
        return env, eval_env

    # TODO: add other online RL env families (e.g. other control suites).
    raise NotImplementedError(
        f'Unsupported online env_type: {env_type!r}. '
        'Add a branch in make_online_env.'
    )



def evaluate_parallel(
    agent, eval_env, num_eval_episodes, config=None, eval_temperature=0, rng=None
):
    """Evaluate ``agent`` in parallel on a vectorized eval env.

    Runs ``num_eval_episodes`` episodes using ``eval_env.num_envs`` parallel
    environments (in ceil(num_eval_episodes / num_envs) rounds) and returns
    means with the same core metric names as ``utils.evaluation.evaluate``.
    """
    del config  # Kept for interface compatibility with evaluate().
    num_envs = eval_env.num_envs
    if rng is None:
        rng = jax.random.PRNGKey(0)

    all_returns = []
    all_lengths = []
    all_final_rewards = []
    all_durations = []

    remaining = int(num_eval_episodes)
    while remaining > 0:
        n = min(num_envs, remaining)
        target = np.zeros(num_envs, dtype=bool)
        target[:n] = True

        obs, _ = eval_env.reset()
        returns = np.zeros(num_envs, dtype=np.float64)
        lengths = np.zeros(num_envs, dtype=np.int64)
        final_rewards = np.zeros(num_envs, dtype=np.float64)
        durations = np.zeros(num_envs, dtype=np.float64)
        # Inactive envs in a partial round are treated as already done.
        dones = ~target
        start_time = time.time()

        while not np.all(dones):
            rng, key = jax.random.split(rng)
            actions = agent.sample_actions(
                observations=obs,
                temperature=eval_temperature,
                seed=key,
            )
            actions = np.asarray(actions, dtype=np.float32)
            obs, rewards, terminated, truncated, _ = eval_env.step(actions)
            rewards = np.asarray(rewards, dtype=np.float64)
            active = target & ~dones
            returns += rewards * active
            lengths += active.astype(np.int64)
            final_rewards = np.where(active, rewards, final_rewards)
            new_dones = np.logical_or(terminated, truncated)
            just_done = active & new_dones
            if np.any(just_done):
                durations[just_done] = time.time() - start_time
            dones = dones | new_dones

        all_returns.extend(returns[:n].tolist())
        all_lengths.extend(lengths[:n].tolist())
        all_final_rewards.extend(final_rewards[:n].tolist())
        all_durations.extend(durations[:n].tolist())
        remaining -= n

    return {
        'episode.return': float(np.mean(all_returns)),
        'episode.final_reward': float(np.mean(all_final_rewards)),
        'episode.length': float(np.mean(all_lengths)),
        'episode.duration': float(np.mean(all_durations)),
    }


def main(_):
    save_root = FLAGS.save_dir
    FLAGS.save_dir = os.path.join(
        os.path.expanduser('~/autodl-tmp'),
        save_root,
        'online',
        FLAGS.agent['agent_name'],
        FLAGS.env_name,
        resolve_cfg_name(FLAGS),
        f'seed{FLAGS.seed}',
    )
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(get_flag_dict(), f)

    config = FLAGS.agent
    # config_flags parses --agent.encoder=None as the string "None".
    if config.get('encoder', None) in ('None', 'none', ''):
        config['encoder'] = None

    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    if FLAGS.video_episodes > 0:
        raise NotImplementedError(
            'Parallel evaluation does not support video_episodes > 0.'
        )

    env, eval_env = make_online_env(
        FLAGS.env_name, FLAGS.seed, FLAGS.env_type
    )
    action_shape = env.action_space.shape

    # Build the replay buffer from an example transition.
    ob, _ = env.reset()
    example_transition = dict(
        observations=np.asarray(ob),
        actions=np.zeros(action_shape, dtype=np.float32),
        rewards=np.zeros((), dtype=np.float32),
        terminals=np.zeros((), dtype=np.float32),
        masks=np.ones((), dtype=np.float32),
        next_observations=np.asarray(ob),
    )
    replay_buffer = ReplayBuffer.create(example_transition, size=FLAGS.buffer_size, seed=FLAGS.seed)

    # Create the online agent.
    agent_class = online_agents[config['agent_name']]
    ex_obs = np.asarray(ob)[None]
    ex_act = np.zeros((1, *action_shape), dtype=np.float32)
    agent = agent_class.create(FLAGS.seed, ex_obs, ex_act, config)

    if FLAGS.restore_path is not None:
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)

    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'train.csv'))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval.csv'))
    print(f'JAX is using: {jax.devices()}')

    first_time = time.time()
    last_time = time.time()
    rng = jax.random.PRNGKey(FLAGS.seed)
    eval_rng_base = jax.random.PRNGKey(FLAGS.seed)
    done = True
    ob = None
    update_info = {}
    expl_metrics = {}
    recent_returns = deque(maxlen=10)
    utd_ratio = max(1, int(FLAGS.utd_ratio))

    for step in tqdm.tqdm(
        range(1, FLAGS.online_steps + 1), smoothing=0.1, dynamic_ncols=True
    ):
        rng, key = jax.random.split(rng)

        if done:
            ob, _ = env.reset()

        # Warm-up with random actions, then use the stochastic actor.
        if step <= FLAGS.start_training:
            action = env.action_space.sample()
        else:
            sample_kwargs = {}
            if config['agent_name'] in ('qgdp', 'wqgdp'):
                # Online interaction uses a single stochastic sample.
                sample_kwargs['eval_bon'] = -1
            action = agent.sample_actions(
                observations=ob, temperature=1, seed=key, **sample_kwargs
            )
        action = np.asarray(action, dtype=np.float32).reshape(action_shape)
        if FLAGS.expl_noise > 0 and step > FLAGS.start_training:
            action = np.clip(
                action + FLAGS.expl_noise * np.random.randn(*action_shape),
                -1.0, 1.0,
            )

        next_ob, reward, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)

        replay_buffer.add_transition(
            dict(
                observations=np.asarray(ob),
                actions=action,
                rewards=np.float32(reward),
                terminals=np.float32(done),
                masks=np.float32(1.0 - float(terminated)),
                next_observations=np.asarray(next_ob),
            )
        )
        ob = next_ob

        if done:
            expl_metrics = {
                f'exploration/{k}': np.mean(v) for k, v in flatten(info).items()
            }
            episode = info.get('episode', {})
            if 'return' in episode:
                recent_returns.append(float(episode['return']))
                expl_metrics['exploration/return_avg10'] = float(
                    np.mean(recent_returns)
                )

        # Update the agent on replay data after the warm-up phase.
        if step > FLAGS.start_training and replay_buffer.size >= config['batch_size']:
            infos = []
            for _ in range(utd_ratio):
                batch = replay_buffer.sample(config['batch_size'])
                agent, update_info = agent.update(batch)
                infos.append(update_info)
            if len(infos) > 1:
                update_info = jax.tree_util.tree_map(
                    lambda *xs: sum(xs) / len(xs), *infos
                )

        # Log training metrics (only once updates have started; the CSV header
        # is fixed at the first logged row).
        if update_info and step % FLAGS.log_interval == 0:
            train_metrics = {
                f'training/{k}': v for k, v in update_info.items()
            }
            train_metrics['time/epoch_time'] = (
                (time.time() - last_time) / FLAGS.log_interval
            )
            train_metrics['time/total_time'] = time.time() - first_time
            train_metrics['replay/size'] = replay_buffer.size
            train_metrics.update(expl_metrics)
            last_time = time.time()
            train_logger.log(train_metrics, step=step)

        # Evaluate.
        if FLAGS.eval_interval != 0 and (
            step == 1 or step % FLAGS.eval_interval == 0
        ):
            eval_rng = jax.random.fold_in(eval_rng_base, step)
            eval_info = evaluate_parallel(
                agent=agent,
                eval_env=eval_env,
                num_eval_episodes=FLAGS.eval_episodes,
                config=config,
                rng=eval_rng,
            )
            eval_metrics = {f'evaluation/{k}': v for k, v in eval_info.items()}
            eval_logger.log(eval_metrics, step=step)

        # Save.
        if FLAGS.save_interval > 0 and step % FLAGS.save_interval == 0:
            save_agent(agent, FLAGS.save_dir, step)

    train_logger.close()
    eval_logger.close()
    env.close()
    eval_env.close()


if __name__ == '__main__':
    app.run(main)
