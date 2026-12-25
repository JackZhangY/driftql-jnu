"""MuJoCo environment utilities.

Gym-style wrapper for gymnasium MuJoCo tasks with the same interface as
``make_dmc_env`` / ``make_env_and_datasets``:

    env, eval_env, train_dataset, val_dataset = make_mujoco_env(...)

MuJoCo tasks are online environments, so ``train_dataset`` and
``val_dataset`` are always ``None`` (kept in the return tuple so call sites can
use the same unpacking).

Wrapping follows the MuJoCo setup used in flow-rl:
  - ``gymnasium.make(env_name, render_mode=...)``,
  - ``RescaleAction`` maps agent actions from [-1, 1] to the task range,
  - ``EpisodeMonitor`` adds episode return/length metrics for ``evaluate``.

Example task names: ``HalfCheetah-v4``, ``Hopper-v4``, ``Walker2d-v4``,
``Ant-v4``, ``Humanoid-v4``.

For headless rendering / video, set ``MUJOCO_GL=egl``.
"""

import gymnasium
from gymnasium.wrappers import RescaleAction

from envs.env_utils import EpisodeMonitor


def _make_env(env_name, seed, max_episode_steps, render_mode, monitor):
    make_kwargs = {}
    if render_mode is not None:
        make_kwargs["render_mode"] = render_mode
    if max_episode_steps is not None:
        make_kwargs["max_episode_steps"] = int(max_episode_steps)

    env = gymnasium.make(env_name, **make_kwargs)
    # Agent actions live in [-1, 1]; scale them to the MuJoCo action range.
    env = RescaleAction(env, min_action=-1.0, max_action=1.0)
    if monitor:
        env = EpisodeMonitor(env)

    # Seed the underlying env RNG. EpisodeMonitor forwards reset arguments.
    env.reset(seed=seed)
    # env.reset(seed) does not seed the action space (RescaleAction creates a
    # fresh Box); seed it explicitly so warm-up action_space.sample() is
    # reproducible across runs.
    env.action_space.seed(seed)
    return env


def make_mujoco_env(
    env_name: str,
    seed: int = 0,
    eval_seed: int = None,
    max_episode_steps: int = None,
    render_mode: str = "rgb_array",
    monitor: bool = True,
):
    """Create a MuJoCo train/eval env pair.

    Mirrors ``make_dmc_env`` and returns ``(env, eval_env, None, None)``.

    Args:
        env_name: Gymnasium MuJoCo task id, e.g. ``"HalfCheetah-v4"``,
            ``"Hopper-v4"``, ``"Walker2d-v4"``, ``"Ant-v4"``.
        seed: Seed for the training env.
        eval_seed: Seed for the evaluation env. Defaults to ``seed + 1000``.
        max_episode_steps: Optional episode length override. If ``None``, the
            gymnasium registry default is used (usually 1000).
        render_mode: Gymnasium render mode. Defaults to ``"rgb_array"`` so
            ``evaluate`` can record videos; pass ``None`` to disable rendering.
        monitor: Wrap both envs with ``EpisodeMonitor`` for episode metrics.

    Returns:
        ``(env, eval_env, None, None)``.
    """
    if eval_seed is None:
        eval_seed = seed + 1000

    env = _make_env(
        env_name,
        seed=seed,
        max_episode_steps=max_episode_steps,
        render_mode=render_mode,
        monitor=monitor,
    )
    eval_env = _make_env(
        env_name,
        seed=eval_seed,
        max_episode_steps=max_episode_steps,
        render_mode=render_mode,
        monitor=monitor,
    )
    return env, eval_env, None, None
