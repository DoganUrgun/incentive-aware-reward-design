"""
mappo/envs.py

Generic vectorized environment wrappers for faster sampling.

All environments are expected to follow this minimal interface:
  reset(seed=None) -> obs_n  with shape [n_agents, obs_dim]
  step(action_n)   -> obs_n, env_reward, done, info

Notes
- These wrappers are environment-agnostic.
- Overcooked-specific adapter lives in `main/overcooked/envs.py`.
"""

import multiprocessing as mp
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np


class DummyVecEnv:
    """Runs N environments in the main Python process."""

    def __init__(self, env_fns: Sequence[Callable[[], Any]]):
        self.envs = [fn() for fn in env_fns]
        if len(self.envs) == 0:
            raise ValueError("DummyVecEnv requires at least one environment")
        self.n_envs = len(self.envs)
        self.n_agents = int(getattr(self.envs[0], "n_agents", 2))

        # Episode tracking for env rewards (generic).
        self._ep_ret = np.zeros(self.n_envs, dtype=np.float32)
        self._ep_len = np.zeros(self.n_envs, dtype=np.int32)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        obs = []
        for i, env in enumerate(self.envs):
            s = None if seed is None else int(seed) + i
            obs.append(env.reset(seed=s))
            self._ep_ret[i] = 0.0
            self._ep_len[i] = 0
        return np.stack(obs, axis=0)  # [n_envs, n_agents, obs_dim]

    def step(self, action_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[dict]]:
        """Step all envs and auto-reset done envs.

        action_batch: np.ndarray [n_envs, n_agents] of int actions.

        Returns:
          obs:   [n_envs, n_agents, obs_dim]
          rew:   [n_envs] env reward scalar
          done:  [n_envs] bool
          infos: list of dict, len n_envs

        Auto-reset:
          If an env is done, it is reset immediately and the returned obs is the first
          observation of the next episode. The info dict contains info["episode"].
        """

        obs_list, rew_list, done_list, infos = [], [], [], []
        for i, env in enumerate(self.envs):
            obs, r, done, info = env.step(action_batch[i])
            self._ep_ret[i] += float(r)
            self._ep_len[i] += 1

            if done:
                # Standard VecEnv behavior: emit episode info, then reset.
                try:
                    info = dict(info)
                except Exception:
                    info = {"raw_info": info}
                info.setdefault("episode", {"r": float(self._ep_ret[i]), "l": int(self._ep_len[i])})
                obs = env.reset()
                self._ep_ret[i] = 0.0
                self._ep_len[i] = 0

            obs_list.append(obs)
            rew_list.append(float(r))
            done_list.append(bool(done))
            infos.append(info)

        return (
            np.stack(obs_list, axis=0),
            np.asarray(rew_list, dtype=np.float32),
            np.asarray(done_list, dtype=np.bool_),
            infos,
        )

    def close(self) -> None:
        for env in self.envs:
            try:
                env.close()
            except Exception:
                pass


def _worker(remote, parent_remote, env_fn):
    parent_remote.close()
    env = env_fn()

    ep_ret = 0.0
    ep_len = 0

    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                seed = data
                obs = env.reset(seed=seed)
                ep_ret = 0.0
                ep_len = 0
                remote.send(obs)
            elif cmd == "step":
                action = data
                obs, r, done, info = env.step(action)
                ep_ret += float(r)
                ep_len += 1

                if done:
                    try:
                        info = dict(info)
                    except Exception:
                        info = {"raw_info": info}
                    info.setdefault("episode", {"r": float(ep_ret), "l": int(ep_len)})
                    obs = env.reset()
                    ep_ret = 0.0
                    ep_len = 0

                remote.send((obs, float(r), bool(done), info))
            elif cmd == "close":
                try:
                    env.close()
                except Exception:
                    pass
                remote.close()
                break
            else:
                raise RuntimeError(f"Unknown command: {cmd}")
    except KeyboardInterrupt:
        # Allow clean Ctrl+C shutdown.
        try:
            env.close()
        except Exception:
            pass


class SubprocVecEnv:
    """Runs N environments in parallel subprocesses.

    This typically speeds up sampling for Python-heavy environments.

    Windows note:
      Use this from a script guarded by:
        if __name__ == '__main__':
      because Windows uses spawn to create processes.
    """

    def __init__(self, env_fns: Sequence[Callable[[], Any]]):
        if len(env_fns) == 0:
            raise ValueError("SubprocVecEnv requires at least one environment")

        self.n_envs = len(env_fns)
        ctx = mp.get_context("spawn")

        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(self.n_envs)])
        self.ps = []
        for work_remote, remote, fn in zip(self.work_remotes, self.remotes, env_fns):
            p = ctx.Process(target=_worker, args=(work_remote, remote, fn), daemon=True)
            p.start()
            work_remote.close()
            self.ps.append(p)

        # Infer n_agents by resetting ONE env (not all of them).
        #
        # Why:
        # - Some environments lazily build and cache heavy planners on first reset.
        # - If we reset all subprocess envs at once here, they may race while writing those caches
        #   (common on Windows + "spawn"), causing corrupted pickle files and worker crashes.
        #
        # By warming up a single worker first, caches get created once, then the later full reset
        # (done by the trainer) can safely load them in parallel.
        self.remotes[0].send(("reset", 0))
        obs0 = np.asarray(self.remotes[0].recv())
        if obs0.ndim != 2:
            raise RuntimeError(f"Env reset must return [n_agents, obs_dim], got shape {obs0.shape}")
        self.n_agents = int(obs0.shape[0])

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        for i, remote in enumerate(self.remotes):
            s = None if seed is None else int(seed) + i
            remote.send(("reset", s))
        obs = [remote.recv() for remote in self.remotes]
        return np.stack(obs, axis=0)

    def step(self, action_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[dict]]:
        for remote, action in zip(self.remotes, action_batch):
            remote.send(("step", action))
        results = [remote.recv() for remote in self.remotes]
        obs, rew, done, infos = zip(*results)
        return (
            np.stack(obs, axis=0),
            np.asarray(rew, dtype=np.float32),
            np.asarray(done, dtype=np.bool_),
            list(infos),
        )

    def close(self) -> None:
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except Exception:
                pass
        for p in self.ps:
            try:
                p.join(timeout=1)
            except Exception:
                pass


def make_vec_env(env_fns: Sequence[Callable[[], Any]], mode: str) -> Any:
    """Factory for vector envs.

    mode:
      - "dummy": main process
      - "subproc": subprocesses
    """
    mode = str(mode).lower().strip()
    if mode == "dummy":
        return DummyVecEnv(env_fns)
    if mode == "subproc":
        return SubprocVecEnv(env_fns)
    raise ValueError(f"Unknown vec env mode: {mode!r}")
