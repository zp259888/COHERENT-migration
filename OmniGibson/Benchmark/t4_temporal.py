"""Wrist-only motion history. No access to the simulator, verifier or object state."""
from collections import deque

import numpy as np


def different(a, b):
    """Reject sensor noise, including two renders of a static grasp."""
    left, right = a['rgb'], b['rgb']
    if left.shape != right.shape or a['step'] == b['step']:
        return False
    delta = np.abs(left[::2, ::2].astype(np.int16) - right[::2, ::2])
    return float((delta.max(axis=2) > 16).mean()) >= .005


def _location(frame):
    geometry = frame['geometry']
    point = np.asarray(geometry.get('tcp_m', geometry['position_m']), dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError('invalid_wrist_pose')
    return point


class WristHistory:
    """Index events by issued actuator command, never by the result of a skill.

    Keep only the endpoints of approach/closure and a bounded sequence of lift
    samples. Data are owned by this command. No simulation steps are performed.
    """
    def __init__(self):
        self.k1 = self.k2 = self.k3 = None
        self.rising = deque(maxlen=40)
        self.closing = self.lifting = False
        self.samples = self.missing = self.last_step = 0

    def tick(self, step, command, read):
        if not (self.closing or self.lifting or command in ('descend', 'close', 'lift')):
            return
        if step <= self.last_step:
            raise ValueError('repeated_wrist_step')
        self.last_step = step
        self.closing |= command == 'close'
        self.lifting |= command == 'lift'
        frame = read()
        self.samples += 1
        if frame is None:
            self.missing += 1
            return
        if self.lifting:
            # A long hold must not evict the entire lift. Compact in order,
            # keeping the endpoints; no extra renders or interpolated frames.
            if len(self.rising) == self.rising.maxlen:
                self.rising = deque(list(self.rising)[::2] + [self.rising[-1]], maxlen=40)
            self.rising.append(frame)
        elif self.closing:
            self.k3 = frame
        else:
            if self.k1 is None:
                self.k1 = frame
            self.k2 = frame

    def select(self, final):
        """Use measured TCP (or camera) travel only for timing."""
        k3 = self.k3
        history = {}
        if self.k1 is not None and self.k1 is not self.k2:
            history['k1'] = self.k1
        if self.k2 is not None:
            history['k2'] = self.k2
        if k3 is not None:
            history['k3'] = k3
        if not self.lifting or k3 is None or final is None or not different(k3, final):
            return history, []
        delta = _location(final) - _location(k3)
        travel_sq = float(delta.dot(delta))
        if travel_sq < .010**2:
            return history, []
        options = []
        for f in self.rising:
            if not k3['step'] < f['step'] < final['step']:
                continue
            fraction = float((_location(f) - _location(k3)).dot(delta) / travel_sq)
            if (.10 <= fraction <= .90 and different(k3, f) and different(f, final)):
                options.append((abs(fraction - .5), f))
        if not options:
            return history, []
        options.sort(key=lambda entry: entry[0])
        primary = history['k4'] = options[0][1]
        trials = [['k3', 'k4', 'after']]
        # A new view must differ from every previous input, not just its neighbour.
        alt = next((f for _, f in options[1:] if different(f, primary)), None)
        if alt is not None:
            history['k4b'] = alt
        for name in ('k2', 'k1'):
            if name in history and all(different(history[name], other)
                                       for other in (k3, primary, final, alt or primary)):
                trials.append([name, 'k4b' if alt else 'k4', 'after'])
                break
        else:
            if alt is not None:
                trials.append(['k3', 'k4b', 'after'])
        return history, trials
