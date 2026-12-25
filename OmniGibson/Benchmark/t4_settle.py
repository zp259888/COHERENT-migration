"""Bounded stop-and-measure policy for wrist observations.

This module observes only the control clock, joint encoders and wrist pose.
No sensor is overwritten or inferred from a desired joint target. A pose that
looks quiet while a velocity channel disagrees never authorizes transport.
"""
import sys

import numpy as np

STABLE_STEPS = 3
QUIET_RAD_S = .08
# These are consecutive control samples, not camera renders. A longer
# disagreement window permits a diagnostic exposure, *never* a ready result.
DISAGREEMENT_STEPS = 2 * STABLE_STEPS
DISAGREEMENT_SECONDS = .48
HOLD_SECONDS = .80


class MotionBlocked(ValueError):
    pass


class SampleClock:
    """Prefer measured simulation time; CPU fixtures use a logical control clock."""
    def __init__(self, clock=None):
        if clock is not None:
            self.read = clock
            self.source = 'control_time'
        elif 'omnigibson' in sys.modules:
            self.read = lambda: sys.modules['omnigibson'].sim.current_time
            self.source = 'simulation_time'
        else:
            self.read = None
            self.source = 'fixture_time'
        self.last = None

    def sample(self, step):
        try:
            stamp = float(self.read() if self.read is not None else step * .040)
        except Exception:
            raise MotionBlocked('observation_clock_unavailable')
        dt = None if self.last is None else stamp - self.last
        # Missing, repeated or excessively delayed measurements cannot certify
        # consecutive samples or weaken the joint safety limits.
        if not np.isfinite(stamp) or (dt is not None and not 0. < dt <= .100001):
            raise MotionBlocked('observation_clock_discontinuity')
        self.last = stamp
        return stamp, dt


class SettleWindow:
    """Move until arrival, brake once, then measure against a fixed hold pose."""
    def __init__(self, clock=None):
        self.clock = SampleClock(clock)
        self.previous = self.anchor = self.bias = None
        self.started = None
        self.quiet = self.stable = self.disagreement = 0
        self.phase = 'move'
        self.capture_candidate = False

    def begin(self, step, record):
        self.now, self.dt = self.clock.sample(step)
        record.update(clock=self.clock.source, time_s=self.now, dt_s=self.dt)

    def update(self, joints, velocities, speed_limit, pos, attitude, arrived, held, record):
        """Return a blocking reason or None. Only phase=ready grants permission."""
        speed = float(np.max(np.abs(velocities)))
        current = (joints.copy(), pos.copy(), attitude)
        prev = self.previous
        self.previous = current
        if prev is not None:
            dq = joints - prev[0]
            fd = dq / self.dt
            delta = float(np.linalg.norm(pos-prev[1]))
            angle = float((prev[2].inv()*attitude).magnitude())
            record.update(difference_rad_s=fd.tolist(), tcp_delta_m=delta, rotation_delta_rad=angle)
            if not np.all(np.abs(dq) <= speed_limit*self.dt + 1.e-6):
                return 'observation_joint_jump'
        if self.started is None:
            if not arrived:
                record['test'] = 'approaching'
                return None
            self.phase = 'hold'
            self.started = self.now
            self.anchor = current
            record['test'] = 'brake'
            return None

        self.phase = 'settle'
        elapsed = self.now-self.started
        record['hold_seconds'] = elapsed
        # Check sample-to-sample change AND cumulative drift relative to a
        # common anchor. Otherwise slow creep can pass a per-step speed test.
        failures = []
        if not arrived:
            failures.append('outside_goal')
        if np.max(np.abs(dq)) > QUIET_RAD_S*self.dt + 1.e-6:
            failures.append('joint_difference')
        if delta > .001 or angle > .010:
            failures.append('tcp_delta')
        q0, p0, a0 = self.anchor
        if (np.max(np.abs(joints-q0)) > .004 or np.linalg.norm(pos-p0) > .001
                or (a0.inv()*attitude).magnitude() > .010):
            failures.append('hold_drift')
        if failures:
            self.anchor = current
            self.quiet = self.stable = self.disagreement = 0
        else:
            self.quiet += 1
            self.stable = self.stable + 1 if speed <= QUIET_RAD_S else 0
            # An alternating or jumping velocity channel might represent
            # sub-tick vibration. Do not offer even a diagnostic view from it.
            if speed > QUIET_RAD_S and np.max(np.abs(fd)) <= QUIET_RAD_S / 4.:
                if (not self.disagreement or
                        np.max(np.abs(velocities-self.bias)) > QUIET_RAD_S):
                    self.bias = velocities.copy()
                    self.disagreement = 0
                self.disagreement += 1
            else:
                self.disagreement = 0
        if speed > QUIET_RAD_S:
            failures.append('joint_velocity')
        record.update(test='+'.join(failures) or 'quiet',
                      disagreement_steps=self.disagreement)
        if self.stable >= STABLE_STEPS:
            self.phase = 'ready'
        elif (elapsed + 1.e-9 >= DISAGREEMENT_SECONDS
              and self.disagreement >= DISAGREEMENT_STEPS):
            self.capture_candidate = bool(held)
            return 'observation_velocity_disagreement'
        elif elapsed + 1.e-9 >= HOLD_SECONDS:
            return 'observation_settle_timeout'
        return None
