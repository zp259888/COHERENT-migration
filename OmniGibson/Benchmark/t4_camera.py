"""Render clean, timestamped RGB at fixed robot-relative mounts (Isaac Sim).

The legacy video path may have no loaded agent sensors. Its viewer camera,
annotated frames and unclocked get_obs() buffers are never evidence sources.
Reuse T4's single USD camera and viewport per robot for all samples and depth.
The mount follows the robot's own rigid link even when the USD hierarchy has
lagged or contains scale. No target pose is read.
"""
import numbers
import os

import numpy as np
from scipy.spatial.transform import Rotation

from t4_contract import CAMERA_PREFIX, FRAME_SOURCES, PhysicsAdvanced, CameraUnavailable
from t4_contract import FRANKA_MOUNTS, FRANKA_AIM


# Link, lens centre, optical-axis point and approximate up, in link coordinates
# (metres). The hand's X offset looks across the pads, normal to closing Y.
# The Franka optical axis crosses the tool axis beyond the aperture.
# Keep the opening in the upper field, leaving central rays free for search.
# Both manipulation cameras follow their wrist, never the object or the room.
MOUNTS = {
    'aliengo_0': ('gripperStator', (-.02, .10, .03), (.14, 0., .01), (0., 0., 1.)),
    'quadrotor_0': ('basket', (-.10, 0., .21), (0., 0., .01), (0., 0., 1.)),
    'franka_0': ('panda_hand', FRANKA_MOUNTS['wrist'], FRANKA_AIM, (1., 0., 0.)),
}
# Alternative fixed extrinsics on the original robot link. Select once before
# the first acquisition. Both choices own the same camera path and viewport.
WRIST_OFFSET = ('gripperStator', (-.02, .12, .03), (.14, 0., 0.), (0., 0., 1.))
WIDTH, HEIGHT = 640, 480
FOCAL, APERTURE = 12., 20.
MAX_RENDERS = 10


def _mount_pose(agent, position, wxyz, mount=None):
    """Isaac Camera world convention (+X forward, +Z up), scalar first."""
    _, eye, centre, up = MOUNTS[agent] if mount is None else mount
    forward = np.subtract(centre, eye)
    forward /= np.linalg.norm(forward)
    left = np.cross(up, forward)
    left /= np.linalg.norm(left)
    mount = Rotation.from_matrix(np.column_stack((forward, left, np.cross(forward, left))))
    link = Rotation.from_quat(np.asarray(wxyz)[[1, 2, 3, 0]])
    return position + link.apply(eye), (link * mount).as_quat()[[3, 0, 1, 2]]


def _usd_quaternion(wxyz):
    """Mount +X forward / +Z up -> USD camera -Z forward / +Y up."""
    q = Rotation.from_quat(np.asarray(wxyz)[[1, 2, 3, 0]])
    basis = Rotation.from_matrix([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])
    return (q * basis).as_quat()[[3, 0, 1, 2]]


def _new_camera(sim, agent):
    from pxr import Gf, UsdGeom
    path = CAMERA_PREFIX + agent
    if sim.stage.GetPrimAtPath(path).IsValid():
        raise RuntimeError('T4 camera path already occupied: ' + path)
    if not np.isclose(UsdGeom.GetStageMetersPerUnit(sim.stage), 1.):
        raise ValueError('Merom camera mounts require a metre stage')
    lens = UsdGeom.Camera.Define(sim.stage, path)
    lens.GetClippingRangeAttr().Set(Gf.Vec2f(.01, 100.))
    lens.GetHorizontalApertureAttr().Set(APERTURE)
    lens.GetVerticalApertureAttr().Set(APERTURE * HEIGHT / WIDTH)
    lens.GetFocalLengthAttr().Set(FOCAL)
    return _ViewportCamera(path, lens, Gf, UsdGeom)


class _ViewportCamera:
    """Own a dedicated camera, viewport and RGB sensor for this robot only."""
    def __init__(self, path, lens, gf, geom):
        self.path, self.gf = path, gf
        self.position = lens.AddTranslateOp(geom.XformOp.PrecisionDouble)
        self.orientation = lens.AddOrientOp(geom.XformOp.PrecisionDouble)
        self.window = None
        self.depth_source = None

    def set_world_pose(self, position, orientation):
        self.position.Set(self.gf.Vec3d(*map(float, position)))
        w, x, y, z = map(float, _usd_quaternion(orientation))
        self.orientation.Set(self.gf.Quatd(w, self.gf.Vec3d(x, y, z)))

    def initialize(self, render):
        from omni.kit.viewport.utility import create_viewport_window
        from omni.syntheticdata import sensors
        import omni.syntheticdata._syntheticdata as sd

        # Same ordering as the bundled VisionSensor, without UI docking,
        # sharing the overview, or attaching annotators to another product.
        self.window = create_viewport_window()
        if self.window is None:
            raise RuntimeError('Cannot create a dedicated T4 viewport')
        render('viewport_created')
        self.api = self.window.viewport_api
        self.api.set_active_camera(self.path)
        for _ in range(3):
            render('bind_camera')
        self.api.set_texture_resolution((WIDTH, HEIGHT))
        for _ in range(3):
            render('set_resolution')
        self.check_binding()
        self.sensor = sensors.create_or_retrieve_sensor(self.api, sd.SensorType.Rgb)
        self.read_rgb = sensors.get_rgb
        # The first buffered texture after sensor creation is not safe to read.
        for _ in range(2):
            render('warmup_rgb')
        self.check_binding()

    def enable_depth(self, render):
        """Use the same viewport, projection and render clock as RGB."""
        from omni.syntheticdata import sensors
        import omni.syntheticdata._syntheticdata as sd

        self.check_binding()
        if self.depth_source:
            return
        # Legacy VisionSensor in this checkout calls the second pair. Never
        # substitute normalized depth, radial range, segmentation or a raycast.
        for name, getter in (('DistanceToImagePlane', 'get_distance_to_image_plane'),
                             ('DepthLinear', 'get_depth_linear')):
            kind = getattr(sd.SensorType, name, None)
            read = getattr(sensors, getter, None)
            if kind is not None and callable(read):
                self.depth_sensor = sensors.create_or_retrieve_sensor(self.api, kind)
                self.read_depth = read
                self.depth_source = name
                for _ in range(2):
                    render('warmup_depth')
                self.check_binding()
                return
        raise CameraUnavailable('No metric image-plane depth sensor')

    def get_depth(self):
        self.check_binding()
        data = np.asarray(self.read_depth(viewport=self.api))
        if data.shape == (HEIGHT, WIDTH, 1):
            data = data[:, :, 0]
        if (data.shape != (HEIGHT, WIDTH) or data.dtype.kind != 'f'
                or not np.any((data > .01) & (data < 100.))):
            raise ValueError('Invalid viewport depth')
        return data.astype(np.float32, copy=True)

    def check_binding(self):
        bound = str(self.api.get_active_camera())
        if bound != self.path:
            raise CameraUnavailable('Viewport camera mismatch: '+bound+' expected '+self.path)
        resolution = tuple(self.api.get_texture_resolution())
        if resolution != (WIDTH, HEIGHT):
            raise CameraUnavailable('Unexpected viewport resolution '+repr(resolution))

    def get_current_frame(self):
        self.check_binding()
        info = getattr(self.api, 'frame_info', None)
        if not isinstance(info, dict):
            return dict(rendering_frame=None, info_type=type(info).__name__)
        return dict(rendering_frame=info.get('frame_number'), info_type='dict',
                    fields=sorted(map(str, info.keys()))[:32])

    def get_rgb(self):
        self.check_binding()
        return self.read_rgb(viewport=self.api)


def _number(number):
    """Read a lossless SDK scalar. Never manufacture a stamp from render calls."""
    if isinstance(number, np.ndarray) and number.size == 1:
        number = number.reshape(-1)[0]
    if isinstance(number, numbers.Integral) and not isinstance(number, bool) and number >= 0:
        return int(number)
    if isinstance(number, (float, np.floating)):
        precision = np.finfo(type(number)).nmant + 1
        if 0 <= number < 2**min(53, precision) and float(number).is_integer():
            return int(number)
    return -1


def _frame_id(frame):
    return _number(frame.get('rendering_frame')) if isinstance(frame, dict) else -1


def _rgb(frame):
    data = np.asarray(frame.get('rgba'))
    valid_rgb = frame.get('format') == 'rgb' and data.shape == (HEIGHT, WIDTH, 3)
    if (data.shape != (HEIGHT, WIDTH, 4) and not valid_rgb) or data.dtype != np.uint8:
        raise ValueError('Invalid viewport RGB shape or type')
    rgb = data[:, :, :3].copy()
    # Even a solid colour can have a large range *between* channels.
    if rgb.max() <= 3 or not np.any(np.ptp(rgb, axis=(0, 1))):
        raise ValueError('Black or constant camera frame')
    return rgb


def _describe(frame):
    raw = frame.get('rendering_frame') if isinstance(frame, dict) else None
    result = dict(stamp_type=type(raw).__name__, stamp=repr(raw)[:80])
    if isinstance(frame, dict):
        result.update(info_type=frame.get('info_type'), fields=frame.get('fields'))
    return result


class RobotCamera:
    def __init__(self, og, env, checkpoint=None):
        self.sim = og.sim
        self.agents = {a.name for a in env.agents}
        self.arm = next((a for a in env.agents if a.name == 'franka_0'), None)
        self.mounts = dict(MOUNTS)
        if os.environ.get('COHERENT_T4_MODE') == 'vlm':
            wrist = os.environ.get('COHERENT_T4_WRIST_MOUNT', 'original')
            if wrist not in ('original', 'offset'):
                raise ValueError('COHERENT_T4_WRIST_MOUNT must be original or offset')
            if wrist == 'offset':
                self.mounts['aliengo_0'] = WRIST_OFFSET
            if os.environ.get('COHERENT_T4_FRANKA_MOUNT', 'wrist') != 'wrist':
                raise ValueError('Invalid Franka camera mount')
        self.cameras = {}
        self.last = {}
        self.diagnostics = {}
        self.checkpoint = checkpoint
        self.stopped = None

    def capture(self, agent, depth=False):
        from t3_observation import Live

        if agent not in self.agents or agent not in self.mounts:
            raise ValueError('No T4 mount for ' + str(agent))
        if self.stopped:
            raise CameraUnavailable(self.stopped)
        sim = self.sim
        step, now = sim.current_time_step_index, float(sim.current_time)
        log = self.diagnostics.setdefault(agent, dict(requests=0, successes=0, failures=0,
                                                      camera=CAMERA_PREFIX+agent))
        log['requests'] += 1
        trace = dict(step=int(step), time=now, attempts=[], renders=0)
        log['last'] = trace
        if log['requests'] == 1:
            log['first'] = trace

        def check_clock():
            try:
                unchanged = sim.current_time_step_index == step and float(sim.current_time) == now
            except Exception as exc:
                raise PhysicsAdvanced('Physics clock lost during RGB acquisition') from exc
            if not unchanged:
                raise PhysicsAdvanced('Physics advanced during RGB acquisition')

        def mark(stage):
            trace['stage'] = stage
            if self.checkpoint:
                self.checkpoint(self.diagnostics)

        def render(stage):
            check_clock()
            trace['renders'] += 1
            mark(stage)
            sim.render()
            check_clock()

        try:
            try:
                mount = self.mounts[agent]
                link = '/World/{}/{}'.format(agent, mount[0])
                log.update(mount_link=link, offset_m=list(mount[1]), aim_m=list(mount[2]))
                mark('read_mount')
                base, base_q = Live.pose(link)
                position, wxyz = _mount_pose(agent, base, base_q, mount=mount)
                trace.update(position_m=position.tolist(), usd_wxyz=_usd_quaternion(wxyz).tolist())
                create = agent not in self.cameras
                if create:
                    mark('create_camera')
                    self.cameras[agent] = _new_camera(sim, agent)
                    check_clock()
                camera = self.cameras[agent]
                mark('set_pose')
                camera.set_world_pose(position=position, orientation=wxyz)
                check_clock()
                if create:
                    mark('initialize_viewport')
                    camera.initialize(render)
                if depth:
                    mark('initialize_depth')
                    camera.enable_depth(render)
                    trace['depth_source'] = camera.depth_source
                mark('read_clock')
                shot = self._read(agent, camera, now, render, mark, trace, depth)
                if depth and agent == 'franka_0':
                    from t4_hand import hand_readings, check_mount
                    mark('read_arm_encoders')
                    shot['geometry'].update(hand_readings(self.arm, base, base_q))
                    check_mount(shot['geometry'])
            finally:
                check_clock()
        except Exception as exc:
            log['failures'] += 1
            trace['error'] = repr(exc)[:500]
            log['last_failure'] = trace
            if trace['stage'] != 'read_mount':
                # Once an acquisition fails, never enter this render path again.
                self.stopped = '{} at {}: {}'.format(agent, trace['stage'], trace['error'])
            if self.checkpoint:
                self.checkpoint(self.diagnostics)
            if isinstance(exc, PhysicsAdvanced) or not self.stopped:
                raise
            raise CameraUnavailable(self.stopped) from exc
        log['successes'] += 1
        log['frame_source'] = FRAME_SOURCES[0]
        mark('accepted')
        return shot

    def _read(self, agent, camera, now, render, mark, trace, depth=False):
        initial = camera.get_current_frame()
        floor = max(self.last.get(agent, -1), _frame_id(initial))
        attempt = dict(source=FRAME_SOURCES[0], floor=floor, stamps=[],
                       initial=_describe(initial))
        trace['attempts'].append(attempt)
        updates = 0
        error = None
        for _ in range(MAX_RENDERS):
            render('wait_viewport')
            frame = camera.get_current_frame()
            number = _frame_id(frame)
            attempt['stamps'].append(number)
            attempt['last_sample'] = _describe(frame)
            if number <= floor:
                continue
            floor = number
            updates += 1
            # Discard two possibly in-flight frames after setting the pose.
            if updates < 3:
                continue
            timestamp = frame.get('rendering_time')
            if timestamp is not None and not np.isclose(float(timestamp), now, atol=.001, rtol=0):
                error = 'Isaac frame time {} differs from simulation {}'.format(timestamp, now)
                continue
            mark('read_rgb')
            try:
                rgb = _rgb(dict(rgba=camera.get_rgb(), format='rgb'))
                if depth:
                    mark('read_depth')
                    depth_m = camera.get_depth()
            except (TypeError, ValueError) as exc:
                error = str(exc)
                continue
            if _frame_id(camera.get_current_frame()) != number:
                error = 'Viewport changed during RGB read'
                continue
            self.last[agent] = number
            attempt.update(accepted=number, sensor_time=None if timestamp is None else float(timestamp))
            shot = dict(rgb=rgb, camera_id=CAMERA_PREFIX + agent, frame_id=number)
            if depth:
                # Keep local calibration out of the model's RGB request.
                shot['geometry'] = dict(depth_m=depth_m, source=camera.depth_source,
                                        camera_id=shot['camera_id'], frame_id=number,
                                        position_m=list(trace['position_m']),
                                        usd_wxyz=list(trace['usd_wxyz']),
                                        focal_px=WIDTH * FOCAL / APERTURE)
            return shot
        raise CameraUnavailable(error or 'No fresh viewport.frame_number ({} updates)'.format(updates))
