"""DMControl environment utilities.

Provides a gym-style wrapper around ``dm_control.suite`` tasks with the same
``make_env_and_datasets``-style interface used elsewhere in this project:

    env, eval_env, train_dataset, val_dataset = make_dmc_env(...)

DMControl tasks are online environments, so ``train_dataset`` and
``val_dataset`` are always ``None`` (kept in the return tuple so call sites can
keep the same unpacking as OGBench / D4RL).

The wrapper mirrors the DMControl integration used in flow-rl:
  - actions are scaled from [-1, 1] to the task's control range,
  - ``frame_skip`` environment steps are executed per agent step (rewards
    summed), and ``frame_stack`` observations are concatenated,
  - state observations are flattened; ``visual=True`` returns RGB frames,
  - episodes are truncated after ``horizon / frame_skip`` agent steps.
"""

from collections import deque

import gymnasium
import numpy as np
from dm_control import suite
from dm_control.suite.pendulum import (
    _COSINE_BOUND,
    _DEFAULT_TIME_LIMIT,
    Physics,
    base,
    collections,
    control,
    get_model_and_assets,
    rewards,
)
from dm_control.suite.wrappers import action_scale
from gymnasium.spaces import Box
from gymnasium.vector import SyncVectorEnv
from shimmy import DmControlCompatibilityV0

from envs.env_utils import EpisodeMonitor


class SwingUpDense(base.Task):
    """Pendulum swing-up with a dense reward."""

    def __init__(self, random=None):
        super().__init__(random=random)

    def initialize_episode(self, physics):
        physics.named.data.qpos["hinge"] = self.random.uniform(-np.pi, np.pi)
        super().initialize_episode(physics)

    def get_observation(self, physics):
        obs = collections.OrderedDict()
        obs["orientation"] = physics.pole_orientation()
        obs["velocity"] = physics.angular_velocity()
        return obs

    def get_reward(self, physics):
        return rewards.tolerance(
            physics.pole_vertical(), (_COSINE_BOUND, 1), margin=1
        )


def make_pendulum_swingup_dense(
    time_limit=_DEFAULT_TIME_LIMIT, random=None, environment_kwargs=None
):
    physics = Physics.from_xml_string(*get_model_and_assets())
    task = SwingUpDense(random=random)
    environment_kwargs = environment_kwargs or {}
    return control.Environment(
        physics, task, time_limit=time_limit, **environment_kwargs
    )


class DMControlEnv(gymnasium.Env):
    """Gym-style wrapper around a ``dm_control`` task.

    ``task`` is ``"<domain>-<task>"``, e.g. ``"cheetah-run"`` or
    ``"pendulum-swingup_dense"``. The latter uses a dense-reward pendulum task.
    """

    metadata = {"render_modes": ["rgb_array"]}
    render_mode = "rgb_array"

    def __init__(
        self,
        task: str,
        seed: int = 0,
        visual: bool = False,
        frame_skip: int = 1,
        frame_stack: int = 1,
        horizon: int = 1000,
        image_size: int = 84,
        camera: int = 0,
    ):
        super().__init__()

        self.task_name = task
        self.seed = seed
        self.visual = visual
        self.frame_skip = int(frame_skip)
        self.frame_stack = int(frame_stack)
        self.horizon = int(horizon)
        self.image_size = int(image_size)
        self.camera = int(camera)

        self.domain, self.task = task.split("-", 1)
        if self.domain == "pendulum" and self.task == "swingup_dense":
            self.env = make_pendulum_swingup_dense(random=seed)
            self.env.task.visualize_reward = False
        else:
            self.env = suite.load(
                self.domain,
                self.task,
                task_kwargs={"random": seed},
                visualize_reward=False,
            )
        # Map agent actions from [-1, 1] to the task's control range.
        self.env = action_scale.Wrapper(self.env, minimum=-1.0, maximum=1.0)

        if self.visual:
            obs_shape = (self.frame_stack * 3, self.image_size, self.image_size)
            self.observation_space = Box(
                low=0, high=255, shape=obs_shape, dtype=np.uint8
            )
        else:
            obs_dim = 0
            for spec in self.env.observation_spec().values():
                obs_dim += int(np.prod(spec.shape))
            obs_dim *= self.frame_stack
            self.observation_space = Box(
                low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
            )

        action_shape = self.env.action_spec().shape
        self.action_space = Box(
            low=-np.ones(action_shape, dtype=np.float32),
            high=np.ones(action_shape, dtype=np.float32),
            dtype=np.float32,
        )
        # Seed the action space RNG so warm-up action_space.sample() is reproducible.
        self.action_space.seed(seed)

        # Number of agent steps per episode.
        self.max_ep_timesteps = max(
            1, (self.horizon + self.frame_skip - 1) // self.frame_skip
        )
        self.t = 0
        self.queue = deque(maxlen=self.frame_stack)

    # ------------------------------------------------------------------ obs
    def get_obs(self, time_step):
        if self.visual:
            return self.render(self.image_size).transpose(2, 0, 1)
        return np.concatenate(
            [
                np.asarray(value, dtype=np.float32).flatten()
                for value in time_step.observation.values()
            ],
            axis=0,
        )

    # ---------------------------------------------------------------- gym API
    def reset(self, **kwargs):
        del kwargs  # Seed is fixed via the constructor.
        self.t = 0
        time_step = self.env.reset()
        obs = self.get_obs(time_step)
        self.queue.clear()
        for _ in range(self.frame_stack):
            self.queue.append(obs)
        return np.concatenate(list(self.queue), axis=0), {}

    def step(self, action):
        self.t += 1
        action = np.asarray(action, dtype=np.float32).reshape(
            self.action_space.shape
        )

        reward = 0.0
        time_step = None
        last = False
        for _ in range(self.frame_skip):
            time_step = self.env.step(action)
            reward += float(time_step.reward or 0.0)
            last = bool(time_step.last())
            if last:
                break

        obs = self.get_obs(time_step)
        self.queue.append(obs)
        done = last or self.t >= self.max_ep_timesteps
        # dm_control does not distinguish termination vs. time limit; the
        # project's EpisodeMonitor only needs ``done`` via terminated/truncated.
        return (
            np.concatenate(list(self.queue), axis=0),
            reward,
            False,
            done,
            {},
        )

    def render(self, size=None):
        size = self.image_size if size is None else int(size)
        camera = {"quadruped": 2}.get(self.domain, self.camera)
        return self.env.physics.render(size, size, camera_id=camera)

    def close(self):
        self.env.close()


class _DMCVectorEnv(gymnasium.Env):
    """Single DMControl env wrapped with Shimmy's DmControlCompatibilityV0.

    Mirrors ``DMControlEnv``'s interface (flattened float32 observations,
    [-1, 1] actions, frame_skip/frame_stack/horizon handling) so it can be
    placed inside ``gymnasium.vector.SyncVectorEnv`` for parallel evaluation.
    """

    metadata = {'render_modes': ['rgb_array']}

    def __init__(
        self,
        task,
        seed=0,
        visual=False,
        frame_skip=1,
        frame_stack=1,
        horizon=1000,
        image_size=84,
        camera=0,
    ):
        super().__init__()
        self.task_name = task
        self.seed = seed
        self.visual = bool(visual)
        self.frame_skip = int(frame_skip)
        self.frame_stack = int(frame_stack)
        self.horizon = int(horizon)
        self.image_size = int(image_size)
        self.camera = int(camera)

        self.domain, self.task = task.split('-', 1)
        self._camera_id = {'quadruped': 2}.get(self.domain, self.camera)
        if self.domain == 'pendulum' and self.task == 'swingup_dense':
            base_env = make_pendulum_swingup_dense(random=seed)
            base_env.task.visualize_reward = False
        else:
            base_env = suite.load(
                self.domain,
                self.task,
                task_kwargs={'random': seed},
                visualize_reward=False,
            )
        scaled_env = action_scale.Wrapper(
            base_env, minimum=-1.0, maximum=1.0
        )
        self._env = DmControlCompatibilityV0(
            scaled_env,
            render_mode='rgb_array' if self.visual else None,
            render_height=self.image_size,
            render_width=self.image_size,
            camera_id=self._camera_id,
        )

        if self.visual:
            self.observation_space = Box(
                low=0,
                high=255,
                shape=(self.frame_stack * 3, self.image_size, self.image_size),
                dtype=np.uint8,
            )
        else:
            obs_dim = sum(
                int(np.prod(spec.shape))
                for spec in scaled_env.observation_spec().values()
            )
            self.observation_space = Box(
                low=-np.inf,
                high=np.inf,
                shape=(obs_dim * self.frame_stack,),
                dtype=np.float32,
            )
        action_shape = scaled_env.action_spec().shape
        self.action_space = Box(
            low=-np.ones(action_shape, dtype=np.float32),
            high=np.ones(action_shape, dtype=np.float32),
            dtype=np.float32,
        )

        self.max_ep_timesteps = max(
            1, (self.horizon + self.frame_skip - 1) // self.frame_skip
        )
        self.t = 0
        self.queue = deque(maxlen=self.frame_stack)

    def _get_obs(self, obs):
        if self.visual:
            return np.asarray(self._env.render(), dtype=np.uint8).transpose(
                2, 0, 1
            )
        return np.concatenate(
            [np.asarray(v, dtype=np.float32).flatten() for v in obs.values()]
        ).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        del seed, options  # RNG is fixed via the constructor seed.
        obs, _ = self._env.reset()
        self.t = 0
        obs = self._get_obs(obs)
        self.queue.clear()
        for _ in range(self.frame_stack):
            self.queue.append(obs)
        return np.concatenate(list(self.queue), axis=0), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(
            self.action_space.shape
        )
        self.t += 1
        reward = 0.0
        last = False
        for _ in range(self.frame_skip):
            obs, r, terminated, truncated, _ = self._env.step(action)
            reward += float(r)
            last = bool(terminated or truncated)
            if last:
                break
        obs = self._get_obs(obs)
        self.queue.append(obs)
        done = last or self.t >= self.max_ep_timesteps
        return (
            np.concatenate(list(self.queue), axis=0),
            reward,
            False,
            done,
            {},
        )

    def close(self):
        self._env.close()


def make_eval_vec_env(
    env_name: str,
    seed: int,
    num_envs: int,
    frame_skip: int = 1,
    frame_stack: int = 1,
    horizon: int = 1000,
    visual: bool = False,
    image_size: int = 84,
    camera: int = 0,
):
    """Create ``num_envs`` parallel DMControl eval envs in a SyncVectorEnv.

    Sub-env ``i`` is seeded with ``seed + i * 100``.
    """

    def _env_fn(env_seed):
        def _thunk():
            return _DMCVectorEnv(
                env_name,
                seed=env_seed,
                visual=visual,
                frame_skip=frame_skip,
                frame_stack=frame_stack,
                horizon=horizon,
                image_size=image_size,
                camera=camera,
            )

        return _thunk

    return SyncVectorEnv(
        [_env_fn(seed + i * 100) for i in range(num_envs)]
    )


def make_dmc_env(
    env_name: str,
    seed: int = 0,
    eval_seed: int = None,
    frame_skip: int = 1,
    frame_stack: int = 1,
    horizon: int = 1000,
    visual: bool = False,
    image_size: int = 84,
    camera: int = 0,
    monitor: bool = True,
    num_eval_envs: int = 10,
):
    """Create a single DMControl train env and a parallel eval env.

    Returns ``(env, eval_env, None, None)``. ``env`` is a single training env;
    ``eval_env`` is a ``SyncVectorEnv`` containing ``num_eval_envs`` parallel
    evaluation envs (sub-env ``i`` seeded with ``eval_seed + i * 100``).
    DMControl is online-only, so the dataset slots are always ``None``.

    Args:
        env_name: ``"<domain>-<task>"``, e.g. ``"cheetah-run"``,
            ``"walker-walk"``, ``"quadruped-walk"``,
            ``"pendulum-swingup_dense"``.
        seed: Seed for the training env.
        eval_seed: Base seed for the evaluation envs. Defaults to ``seed + 1000``.
        frame_skip: Number of raw env steps per agent step (rewards summed).
        frame_stack: Number of observations concatenated into one state.
        horizon: Raw env-step horizon; episode length in agent steps is
            ``ceil(horizon / frame_skip)``.
        visual: Return stacked RGB frames instead of state observations.
        image_size: Render size for visual observations / ``render()``.
        camera: Camera id used by ``render`` (quadruped defaults to 2).
        monitor: Wrap the training env with ``EpisodeMonitor``.
        num_eval_envs: Number of parallel evaluation environments.

    Returns:
        ``(env, eval_env, None, None)``.
    """
    if eval_seed is None:
        eval_seed = seed + 1000

    env = DMControlEnv(
        task=env_name,
        seed=seed,
        visual=visual,
        frame_skip=frame_skip,
        frame_stack=frame_stack,
        horizon=horizon,
        image_size=image_size,
        camera=camera,
    )
    if monitor:
        env = EpisodeMonitor(env)

    eval_env = make_eval_vec_env(
        env_name,
        seed=eval_seed,
        num_envs=num_eval_envs,
        frame_skip=frame_skip,
        frame_stack=frame_stack,
        horizon=horizon,
        visual=visual,
        image_size=image_size,
        camera=camera,
    )

    # Initialise the training env (same convention as make_env_and_datasets).
    env.reset()

    return env, eval_env, None, None
