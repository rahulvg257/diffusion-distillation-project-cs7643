# Vendored Push-T environment

Source: https://github.com/real-stanford/diffusion_policy (Chi et al., 2023),
licensed under the MIT License (see `LICENSE` in this directory, copied verbatim).

Upstream commit fetched: `5ba07ac6661db573af695b419a7947ecb704690f`
(`refs/heads/main` on 2026-11-02, via `git ls-remote`; files fetched from
`raw.githubusercontent.com/real-stanford/diffusion_policy/<commit>/...`).

| Vendored file          | Upstream path                                    | Upstream SHA-256 of fetched file |
|------------------------|--------------------------------------------------|----------------------------------|
| `pusht_env.py`         | `diffusion_policy/env/pusht/pusht_env.py`        | `759107dc0ea6017b8afe3380ce23817713edf26af725fc4f03c0416ced940bd0` |
| `pusht_image_env.py`   | `diffusion_policy/env/pusht/pusht_image_env.py`  | `b0a15ddbdfedfea1ffbd6119fd1266fc2b238ef08b1758dc3e1db0f7054353cc` |
| `pymunk_override.py`   | `diffusion_policy/env/pusht/pymunk_override.py`  | `85e7c54b5e9630a9f7e675250ee514ae9b2249d11654ec0811d8e4bcf413fe39` |
| `LICENSE`              | `LICENSE`                                        | `304e99a48271e10820f71a1b86ef395c06c100d7f68dd1d308790d1064fc4d41` |

`pymunk_override.py` and `LICENSE` are unmodified copies. The Python files were
reformatted with Black (whitespace only). All semantic modifications are marked
with `# PORT:` comments in the source and listed here.

## Modifications to `pusht_env.py`

1. **Gymnasium port (signatures only).** `import gym` -> `import gymnasium as gym`;
   `metadata` uses the Gymnasium keys `render_modes` / `render_fps` (the control
   rate still reads 10 Hz from `metadata`). `reset(self, *, seed=None, options=None)`
   calls `super().reset(seed=seed)`, records the seed, and returns `(obs, info)`.
   `step` returns `(obs, reward, terminated, truncated=False, info)` where
   `terminated` is upstream's `done` (`coverage > 0.95`, strict). `render` takes a
   default `mode="rgb_array"`. Dynamics, PD controller, rendering, reward and the
   termination rule are unchanged.
2. **No global-RNG seeding.** Upstream's `seed()` method (which drew a seed from
   NumPy's global RNG in `__init__`) is removed; `_seed` starts as `None` and
   `reset()` raises if neither a seed nor `reset_to_state` has been supplied.
3. **Initial-state draw factored out.** `initial_state_for_seed(seed)` reproduces
   DP's draw verbatim: `RandomState(seed)`, `randint(50, 450)` x2,
   `randint(100, 400)` x2, `randn() * 2 * pi - pi`.
4. **`coverage` in `info`.** The coverage computation in `step()` is moved,
   unchanged, into `_coverage()`; `_get_info(coverage)` adds a `coverage` key.
   `reset()` also reports coverage in its `info`.
5. **`get_state()` / `set_state_exact(state)` / `PushTState`.** `get_state()`
   returns poses (raw block angle, not reduced mod 2*pi) plus agent velocity,
   block velocity and block angular velocity. `set_state_exact` accepts a
   `PushTState` or a 5-vector pose, assigns the block angle *before* its position
   (so the body origin lands exactly on the requested position), zeroes all
   velocities, refreshes pymunk's collision caches (`reindex_shapes_for_body`)
   without stepping the physics, re-renders and returns `(obs, info)`. This is
   distinct from the legacy `_set_state` used by `reset`, which is unchanged and
   still advances the simulation by one sub-step.
6. **`_setup_space()`** wraps upstream's `reset()` body (`_setup()` plus the optional
   `block_cog` / `damping` overrides) so `set_state_exact` can build a space before
   any `reset`.
7. Import path of `DrawOptions` changed to `diff_dist.envs.pusht.pymunk_override`.
8. **Additions for the perturbation-recovery study** (final-stage spec
   `docs/pseudocode/final/final_pusht_ctm_student_recovery.tex`, Sec. 6,
   Algs. 9-11). None of them changes dynamics, rendering, reward or termination,
   and none is called by `reset` or `step`.
   - `set_state_full(state)`: like `set_state_exact`, but takes a `PushTState`
     only and restores the stored agent velocity, block velocity and block
     angular velocity instead of zeroing them. No physics step; re-renders;
     returns `(obs, info)`. The solver's contact caches are not restored.
   - `rebuild_space()`: replaces the pymunk space by a freshly built one (the
     body of upstream's `reset()` before the state is set, i.e. `_setup_space()`)
     and clears `latest_action`, so nothing carries over between trials.
   - `collision_slop`, `agent_radius` (properties): the collision slop of the
     current space and the radius of the agent's circle shape, read from pymunk.
   - `penetration_depth(state)`: `max(0, max_j [r_agent - d_j])`, where `d_j`
     is pymunk's signed point-query distance (negative inside) from the agent
     centre to block polygon `j`, evaluated on a detached copy of the block
     placed at the pose of `state` (`Shape.cache_bb()` updates its geometry).
   - `wall_interior()` / `block_inside_walls(state)`: the square left free by
     the four wall segments (centre lines moved inwards by the segment radius),
     and whether every block vertex at the pose of `state` lies inside it.
   - `coverage_of_state(state)`: the coverage formula of `_coverage()` applied
     to the detached block copy at the pose of `state`.
   - `_detached_block(pose)`: helper building that copy (same mass, moment,
     centre of gravity and polygon vertices as the block; member of no space).

## Modifications to `pusht_image_env.py`

1. `from gym import spaces` -> `from gymnasium import spaces`; `metadata` keys as above;
   `render` takes a default `mode="rgb_array"`.
2. Import path of `PushTEnv` changed to `diff_dist.envs.pusht.pusht_env`.

## Dependency pins

`pymunk` is pinned to `>=6.2,<7`: pymunk 7 removed `Space.add_collision_handler`,
which the upstream environment uses for contact counting. Upstream was developed
against pymunk 6.2.1.
