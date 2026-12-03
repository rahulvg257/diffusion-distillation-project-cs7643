# Vendored from real-stanford/diffusion_policy (MIT), file
# diffusion_policy/env/pusht/pusht_env.py at the commit recorded in NOTICE.md.
# Modifications relative to upstream are listed in NOTICE.md and marked "PORT:" below.
# Dynamics, rendering, reward and termination are unchanged.

from dataclasses import dataclass

import gymnasium as gym
from gymnasium import spaces

import collections
import numpy as np
import pygame
import pymunk
import pymunk.pygame_util
from pymunk.vec2d import Vec2d
import shapely.geometry as sg
import cv2
import skimage.transform as st
from diff_dist.envs.pusht.pymunk_override import DrawOptions

# PORT: DP's seed -> initial state draw, factored out so it can be tested directly.
AGENT_INIT_LOW, AGENT_INIT_HIGH = 50, 450
BLOCK_INIT_LOW, BLOCK_INIT_HIGH = 100, 400


def initial_state_for_seed(seed: int) -> np.ndarray:
    """Draw ``(agent_x, agent_y, block_x, block_y, block_angle)`` exactly as DP does.

    ``RandomState(seed)``: ``randint(50, 450)`` twice, ``randint(100, 400)`` twice,
    then ``randn() * 2 * pi - pi``, in that order.
    """
    rs = np.random.RandomState(seed=seed)
    return np.array(
        [
            rs.randint(AGENT_INIT_LOW, AGENT_INIT_HIGH),
            rs.randint(AGENT_INIT_LOW, AGENT_INIT_HIGH),
            rs.randint(BLOCK_INIT_LOW, BLOCK_INIT_HIGH),
            rs.randint(BLOCK_INIT_LOW, BLOCK_INIT_HIGH),
            rs.randn() * 2 * np.pi - np.pi,
        ]
    )


# PORT: full simulator state for the perturbation-study hooks (spec Sec. 6).
@dataclass(frozen=True)
class PushTState:
    """Poses and velocities of the agent and block."""

    pose: np.ndarray  # (5,): agent_x, agent_y, block_x, block_y, block_angle (rad)
    agent_velocity: np.ndarray  # (2,)
    block_velocity: np.ndarray  # (2,)
    block_angular_velocity: float


def pymunk_to_shapely(body, shapes):
    geoms = list()
    for shape in shapes:
        if isinstance(shape, pymunk.shapes.Poly):
            verts = [body.local_to_world(v) for v in shape.get_vertices()]
            verts += [verts[0]]
            geoms.append(sg.Polygon(verts))
        else:
            raise RuntimeError(f"Unsupported shape type {type(shape)}")
    geom = sg.MultiPolygon(geoms)
    return geom


class PushTEnv(gym.Env):
    # PORT: gymnasium metadata keys; control rate is unchanged (10 Hz).
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}
    reward_range = (0.0, 1.0)

    def __init__(
        self,
        legacy=False,
        block_cog=None,
        damping=None,
        render_action=True,
        render_size=96,
        reset_to_state=None,
    ):
        # PORT: no draw from numpy's global RNG at construction; a seed must be
        # supplied to reset() (or reset_to_state set) before the first episode.
        self._seed = None
        self.window_size = ws = 512  # The size of the PyGame window
        self.render_size = render_size
        self.sim_hz = 100
        # Local controller params.
        self.k_p, self.k_v = 100, 20  # PD control.z
        self.control_hz = self.metadata["render_fps"]
        # legcay set_state for data compatibility
        self.legacy = legacy

        # agent_pos, block_pos, block_angle
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0], dtype=np.float64),
            high=np.array([ws, ws, ws, ws, np.pi * 2], dtype=np.float64),
            shape=(5,),
            dtype=np.float64,
        )

        # positional goal for agent
        self.action_space = spaces.Box(
            low=np.array([0, 0], dtype=np.float64),
            high=np.array([ws, ws], dtype=np.float64),
            shape=(2,),
            dtype=np.float64,
        )

        self.block_cog = block_cog
        self.damping = damping
        self.render_action = render_action

        """
        If human-rendering is used, `self.window` will be a reference
        to the window that we draw to. `self.clock` will be a clock that is used
        to ensure that the environment is rendered at the correct framerate in
        human-mode. They will remain `None` until human-mode is used for the
        first time.
        """
        self.window = None
        self.clock = None
        self.screen = None

        self.space = None
        self.teleop = None
        self.render_buffer = None
        self.latest_action = None
        self.reset_to_state = reset_to_state

    def reset(self, *, seed=None, options=None):
        # PORT: Gymnasium signature; returns (obs, info) and records the seed.
        super().reset(seed=seed)
        if seed is not None:
            self._seed = seed
        if self.reset_to_state is None and self._seed is None:
            raise ValueError(
                "reset() needs a seed (or reset_to_state) for the first episode"
            )
        seed = self._seed
        self._setup_space()

        # use legacy RandomState for compatibility
        state = self.reset_to_state
        if state is None:
            state = initial_state_for_seed(seed)
        self._set_state(state)

        observation = self._get_obs()
        info = self._get_info(self._coverage())
        return observation, info

    def step(self, action):
        dt = 1.0 / self.sim_hz
        self.n_contact_points = 0
        n_steps = self.sim_hz // self.control_hz
        if action is not None:
            self.latest_action = action
            for i in range(n_steps):
                # Step PD control.
                # self.agent.velocity = self.k_p * (act - self.agent.position)    # P control works too.
                acceleration = self.k_p * (action - self.agent.position) + self.k_v * (
                    Vec2d(0, 0) - self.agent.velocity
                )
                self.agent.velocity += acceleration * dt

                # Step physics.
                self.space.step(dt)

        # compute reward
        coverage = self._coverage()
        reward = np.clip(coverage / self.success_threshold, 0, 1)
        done = coverage > self.success_threshold

        observation = self._get_obs()
        info = self._get_info(coverage)

        # PORT: Gymnasium 5-tuple; `done` is termination, truncation is the caller's.
        return observation, reward, done, False, info

    def render(self, mode="rgb_array"):
        return self._render_frame(mode)

    def teleop_agent(self):
        TeleopAgent = collections.namedtuple("TeleopAgent", ["act"])

        def act(obs):
            act = None
            mouse_position = pymunk.pygame_util.from_pygame(
                Vec2d(*pygame.mouse.get_pos()), self.screen
            )
            if self.teleop or (mouse_position - self.agent.position).length < 30:
                self.teleop = True
                act = mouse_position
            return act

        return TeleopAgent(act)

    def _get_obs(self):
        obs = np.array(
            tuple(self.agent.position)
            + tuple(self.block.position)
            + (self.block.angle % (2 * np.pi),)
        )
        return obs

    def _get_goal_pose_body(self, pose):
        mass = 1
        inertia = pymunk.moment_for_box(mass, (50, 100))
        body = pymunk.Body(mass, inertia)
        # preserving the legacy assignment order for compatibility
        # the order here doesn't matter somehow, maybe because CoM is aligned with body origin
        body.position = pose[:2].tolist()
        body.angle = pose[2]
        return body

    def _coverage(self):
        # PORT: factored out of step() unchanged so reset()/set_state_exact() can
        # report coverage in info.
        goal_body = self._get_goal_pose_body(self.goal_pose)
        goal_geom = pymunk_to_shapely(goal_body, self.block.shapes)
        block_geom = pymunk_to_shapely(self.block, self.block.shapes)

        intersection_area = goal_geom.intersection(block_geom).area
        goal_area = goal_geom.area
        return intersection_area / goal_area

    def _get_info(self, coverage):
        n_steps = self.sim_hz // self.control_hz
        n_contact_points_per_step = int(np.ceil(self.n_contact_points / n_steps))
        info = {
            "pos_agent": np.array(self.agent.position),
            "vel_agent": np.array(self.agent.velocity),
            "block_pose": np.array(list(self.block.position) + [self.block.angle]),
            "goal_pose": self.goal_pose,
            "n_contacts": n_contact_points_per_step,
            # PORT: coverage exposed per step (spec Sec. 6).
            "coverage": coverage,
        }
        return info

    def _render_frame(self, mode):

        if self.window is None and mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
        if self.clock is None and mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((255, 255, 255))
        self.screen = canvas

        draw_options = DrawOptions(canvas)

        # Draw goal pose.
        goal_body = self._get_goal_pose_body(self.goal_pose)
        for shape in self.block.shapes:
            goal_points = [
                pymunk.pygame_util.to_pygame(
                    goal_body.local_to_world(v), draw_options.surface
                )
                for v in shape.get_vertices()
            ]
            goal_points += [goal_points[0]]
            pygame.draw.polygon(canvas, self.goal_color, goal_points)

        # Draw agent and block.
        self.space.debug_draw(draw_options)

        if mode == "human":
            # The following line copies our drawings from `canvas` to the visible window
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()

            # the clock is already ticked during in step for "human"

        img = np.transpose(np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2))
        img = cv2.resize(img, (self.render_size, self.render_size))
        if self.render_action:
            if self.render_action and (self.latest_action is not None):
                action = np.array(self.latest_action)
                coord = (action / 512 * 96).astype(np.int32)
                marker_size = int(8 / 96 * self.render_size)
                thickness = int(1 / 96 * self.render_size)
                cv2.drawMarker(
                    img,
                    coord,
                    color=(255, 0, 0),
                    markerType=cv2.MARKER_CROSS,
                    markerSize=marker_size,
                    thickness=thickness,
                )
        return img

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()

    def _handle_collision(self, arbiter, space, data):
        self.n_contact_points += len(arbiter.contact_point_set.points)

    def _set_state(self, state):
        if isinstance(state, np.ndarray):
            state = state.tolist()
        pos_agent = state[:2]
        pos_block = state[2:4]
        rot_block = state[4]
        self.agent.position = pos_agent
        # setting angle rotates with respect to center of mass
        # therefore will modify the geometric position
        # if not the same as CoM
        # therefore should be modified first.
        if self.legacy:
            # for compatibility with legacy data
            self.block.position = pos_block
            self.block.angle = rot_block
        else:
            self.block.angle = rot_block
            self.block.position = pos_block

        # Run physics to take effect
        self.space.step(1.0 / self.sim_hz)

    # PORT: state access for the perturbation study (spec Sec. 6 / Alg. 9 hooks).
    def get_state(self):
        """Return the current poses and velocities as a :class:`PushTState`."""
        pose = np.array(
            tuple(self.agent.position)
            + tuple(self.block.position)
            + (self.block.angle,),
            dtype=np.float64,
        )
        return PushTState(
            pose=pose,
            agent_velocity=np.array(self.agent.velocity, dtype=np.float64),
            block_velocity=np.array(self.block.velocity, dtype=np.float64),
            block_angular_velocity=float(self.block.angular_velocity),
        )

    def set_state_exact(self, state):
        """Set poses exactly, zero all velocities, do not step physics, re-render.

        ``state`` is a :class:`PushTState` or a 5-vector
        ``(agent_x, agent_y, block_x, block_y, block_angle)``. The block angle is
        assigned before its position so the body origin lands exactly on the
        requested position (pymunk rotates about the centre of mass). Returns
        ``(obs, info)`` like :meth:`reset`.
        """
        pose = state.pose if isinstance(state, PushTState) else np.asarray(state)
        if pose.shape != (5,):
            raise ValueError(f"Expected a 5-vector pose, got shape {pose.shape}")
        if self.space is None:
            self._setup_space()
        pose = pose.tolist()
        self.agent.position = pose[:2]
        self.agent.velocity = (0.0, 0.0)
        self.block.angle = pose[4]
        self.block.position = pose[2:4]
        self.block.velocity = (0.0, 0.0)
        self.block.angular_velocity = 0.0
        # Refresh collision caches without advancing the simulation.
        self.space.reindex_shapes_for_body(self.agent)
        self.space.reindex_shapes_for_body(self.block)
        self.n_contact_points = 0
        observation = self._get_obs()
        info = self._get_info(self._coverage())
        return observation, info

    # PORT: additions for the perturbation-recovery study (final spec Sec. 6,
    # Algs. 9-11): velocity-preserving state restore, an explicit rebuild of the
    # physics space and the geometric quantities of the validity check.
    def rebuild_space(self):
        """Replace the physics space by a freshly built one (no state carried over).

        Bodies return to their construction poses; call :meth:`set_state_full`
        afterwards. The last rendered command marker is cleared as well.
        """
        self._setup_space()
        self.latest_action = None

    def set_state_full(self, state):
        """Set poses *and* velocities, do not step physics, re-render.

        ``state`` is a :class:`PushTState` (as returned by :meth:`get_state`):
        positions in simulator units, the block angle in radians, linear
        velocities in units/s and the block's angular velocity in rad/s. As in
        :meth:`set_state_exact` the block angle is assigned before its position.
        Returns ``(obs, info)`` like :meth:`reset`. The solver's internal contact
        caches are not part of the state and cannot be restored.
        """
        if not isinstance(state, PushTState):
            raise TypeError(f"Expected a PushTState, got {type(state)}")
        if state.pose.shape != (5,):
            raise ValueError(f"Expected a 5-vector pose, got shape {state.pose.shape}")
        if self.space is None:
            self._setup_space()
        pose = state.pose.tolist()
        self.agent.position = pose[:2]
        self.agent.velocity = tuple(float(v) for v in state.agent_velocity)
        self.block.angle = pose[4]
        self.block.position = pose[2:4]
        self.block.velocity = tuple(float(v) for v in state.block_velocity)
        self.block.angular_velocity = float(state.block_angular_velocity)
        # Refresh collision caches without advancing the simulation.
        self.space.reindex_shapes_for_body(self.agent)
        self.space.reindex_shapes_for_body(self.block)
        self.n_contact_points = 0
        observation = self._get_obs()
        info = self._get_info(self._coverage())
        return observation, info

    @property
    def collision_slop(self):
        """Collision slop of the current physics space (simulator units)."""
        if self.space is None:
            self._setup_space()
        return self.space.collision_slop

    @property
    def agent_radius(self):
        """Radius of the agent disc, read from its collision shape."""
        if self.space is None:
            self._setup_space()
        (shape,) = self.agent.shapes
        return shape.radius

    def _detached_block(self, pose):
        """A copy of the block's body and polygons placed at ``pose``.

        The copy belongs to no space, so placing it never touches the
        simulation. ``cache_bb`` updates each polygon's world-space geometry to
        the body's pose, which point queries and vertex look-ups rely on.
        """
        if self.space is None:
            self._setup_space()
        body = pymunk.Body(self.block.mass, self.block.moment)
        body.center_of_gravity = self.block.center_of_gravity
        # ``Body.shapes`` is a set; sorting the polygons by their local vertices
        # makes every quantity derived from the copy independent of its order.
        polygons = sorted(
            [tuple(vertex) for vertex in shape.get_vertices()]
            for shape in self.block.shapes
        )
        shapes = [pymunk.Poly(body, polygon) for polygon in polygons]
        body.angle = float(pose[4])
        body.position = (float(pose[2]), float(pose[3]))
        for shape in shapes:
            shape.cache_bb()
        return body, shapes

    def penetration_depth(self, state):
        """Largest per-polygon penetration of the agent disc into the block.

        ``max(0, max_j [r_agent - d_j])`` with ``d_j`` pymunk's *signed*
        point-query distance (negative inside) from the agent centre to block
        polygon ``j`` at the pose of ``state`` (final Alg. 10, line 2). An agent
        centre inside a polygon therefore gives more than the agent radius.
        """
        _, shapes = self._detached_block(state.pose)
        agent_centre = (float(state.pose[0]), float(state.pose[1]))
        deepest = max(
            self.agent_radius - shape.point_query(agent_centre).distance
            for shape in shapes
        )
        return max(0.0, deepest)

    def wall_interior(self):
        """``(low, high)`` of the square the walls leave free, in simulator units.

        Read from the wall segments of the space: the inner face of a wall is
        its centre line moved inwards by the segment radius.
        """
        if self.space is None:
            self._setup_space()
        walls = [
            shape
            for shape in self.space.static_body.shapes
            if isinstance(shape, pymunk.Segment)
        ]
        centre_lines = [
            c for wall in walls for point in (wall.a, wall.b) for c in point
        ]
        radius = max(wall.radius for wall in walls)
        return min(centre_lines) + radius, max(centre_lines) - radius

    def block_inside_walls(self, state):
        """True if every block vertex at the pose of ``state`` lies inside the walls."""
        body, shapes = self._detached_block(state.pose)
        low, high = self.wall_interior()
        return all(
            low <= coordinate <= high
            for shape in shapes
            for vertex in shape.get_vertices()
            for coordinate in body.local_to_world(vertex)
        )

    def coverage_of_state(self, state):
        """Goal coverage of the block at the pose of ``state`` (as ``_coverage``)."""
        body, shapes = self._detached_block(state.pose)
        goal_body = self._get_goal_pose_body(self.goal_pose)
        goal_geom = pymunk_to_shapely(goal_body, shapes)
        block_geom = pymunk_to_shapely(body, shapes)
        return goal_geom.intersection(block_geom).area / goal_geom.area

    def _set_state_local(self, state_local):
        agent_pos_local = state_local[:2]
        block_pose_local = state_local[2:]
        tf_img_obj = st.AffineTransform(
            translation=self.goal_pose[:2], rotation=self.goal_pose[2]
        )
        tf_obj_new = st.AffineTransform(
            translation=block_pose_local[:2], rotation=block_pose_local[2]
        )
        tf_img_new = st.AffineTransform(matrix=tf_img_obj.params @ tf_obj_new.params)
        agent_pos_new = tf_img_new(agent_pos_local)
        new_state = np.array(
            list(agent_pos_new[0])
            + list(tf_img_new.translation)
            + [tf_img_new.rotation]
        )
        self._set_state(new_state)
        return new_state

    def _setup_space(self):
        # PORT: upstream reset() body (setup + optional CoG/damping overrides),
        # shared by reset() and set_state_exact().
        self._setup()
        if self.block_cog is not None:
            self.block.center_of_gravity = self.block_cog
        if self.damping is not None:
            self.space.damping = self.damping

    def _setup(self):
        self.space = pymunk.Space()
        self.space.gravity = 0, 0
        self.space.damping = 0
        self.teleop = False
        self.render_buffer = list()

        # Add walls.
        walls = [
            self._add_segment((5, 506), (5, 5), 2),
            self._add_segment((5, 5), (506, 5), 2),
            self._add_segment((506, 5), (506, 506), 2),
            self._add_segment((5, 506), (506, 506), 2),
        ]
        self.space.add(*walls)

        # Add agent, block, and goal zone.
        self.agent = self.add_circle((256, 400), 15)
        self.block = self.add_tee((256, 300), 0)
        self.goal_color = pygame.Color("LightGreen")
        self.goal_pose = np.array([256, 256, np.pi / 4])  # x, y, theta (in radians)

        # Add collision handling
        self.collision_handeler = self.space.add_collision_handler(0, 0)
        self.collision_handeler.post_solve = self._handle_collision
        self.n_contact_points = 0

        self.max_score = 50 * 100
        self.success_threshold = 0.95  # 95% coverage.

    def _add_segment(self, a, b, radius):
        shape = pymunk.Segment(self.space.static_body, a, b, radius)
        shape.color = pygame.Color(
            "LightGray"
        )  # https://htmlcolorcodes.com/color-names
        return shape

    def add_circle(self, position, radius):
        body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        body.position = position
        body.friction = 1
        shape = pymunk.Circle(body, radius)
        shape.color = pygame.Color("RoyalBlue")
        self.space.add(body, shape)
        return body

    def add_box(self, position, height, width):
        mass = 1
        inertia = pymunk.moment_for_box(mass, (height, width))
        body = pymunk.Body(mass, inertia)
        body.position = position
        shape = pymunk.Poly.create_box(body, (height, width))
        shape.color = pygame.Color("LightSlateGray")
        self.space.add(body, shape)
        return body

    def add_tee(
        self,
        position,
        angle,
        scale=30,
        color="LightSlateGray",
        mask=pymunk.ShapeFilter.ALL_MASKS(),
    ):
        mass = 1
        length = 4
        vertices1 = [
            (-length * scale / 2, scale),
            (length * scale / 2, scale),
            (length * scale / 2, 0),
            (-length * scale / 2, 0),
        ]
        inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)
        vertices2 = [
            (-scale / 2, scale),
            (-scale / 2, length * scale),
            (scale / 2, length * scale),
            (scale / 2, scale),
        ]
        inertia2 = pymunk.moment_for_poly(mass, vertices=vertices1)
        body = pymunk.Body(mass, inertia1 + inertia2)
        shape1 = pymunk.Poly(body, vertices1)
        shape2 = pymunk.Poly(body, vertices2)
        shape1.color = pygame.Color(color)
        shape2.color = pygame.Color(color)
        shape1.filter = pymunk.ShapeFilter(mask=mask)
        shape2.filter = pymunk.ShapeFilter(mask=mask)
        body.center_of_gravity = (
            shape1.center_of_gravity + shape2.center_of_gravity
        ) / 2
        body.position = position
        body.angle = angle
        body.friction = 1
        self.space.add(body, shape1, shape2)
        return body
