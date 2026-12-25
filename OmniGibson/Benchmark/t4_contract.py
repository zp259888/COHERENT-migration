"""T4 public contract and evaluation rules. Also imported on a stdlib-only Docker host."""
import hashlib
import json
import math
import re

from t3_config import POLICY

PREVIOUS = 'merom-apple-t4-vlm-v2.3'
V24 = 'merom-apple-t4-vlm-v2.4'
V25 = 'merom-apple-t4-vlm-v2.5'
V26 = 'merom-apple-t4-vlm-v2.6'
V27 = 'merom-apple-t4-vlm-v2.7'
V28 = 'merom-apple-t4-vlm-v2.8'
VERSION = 'merom-apple-t4-vlm-v2.9'
# panda_hand local coordinates in metres. +Z points out of the fingers.
# The original mount is accepted only for versioned historical sensor replay.
LEGACY_WRIST, LEGACY_AIM = (-.16, 0., .045), (0., 0., .10)
FRANKA_MOUNTS = {'wrist': (-.190, 0., -.030)}
FRANKA_AIM = (0., 0., .210)
CAMERA_PREFIX = '/World/T4_RGB_'
FRAME_SOURCES = ('viewport.frame_number',)


class CameraUnavailable(RuntimeError):
    """The dedicated viewport failed. Stop before any subsequent render."""


class PhysicsAdvanced(RuntimeError):
    """A render changed simulation time. Counting or retrying it as RGB is unsafe."""


STATES = ('succeeded', 'failed', 'unknown')
FLIGHT = ('quadrotor_takeoff', 'quadrotor_move_with_waypoints', 'quadrotor_land')
PICKS = ('aliengo_arm_pick', 'franka_pick')
PLACES = ('aliengo_arm_place', 'franka_place')
GOAL = 'franka_verify_apple_goal'
PRECHECK = PICKS + PLACES + FLIGHT
VISUAL_SKILLS = PRECHECK + (GOAL,)

# Optional diagnostic stops in this demo itinerary. Only the validation
# harness and host audit consume this map. It never enters a visual decision.
VALIDATION_STOPS = {
    'pick': (PICKS[0], 'picked'),
    'handover': (FLIGHT[-1], 'landed'),
    'receive': (PICKS[1], 'received'),
}

SKILLS = {
    'aliengo_0': (PICKS[0], PLACES[0], 'aliengo_arm_open_gripper', 'aliengo_arm_move_with_waypoints',
                  'aliengo_dog_stand_begin_to_move', 'aliengo_dog_move_with_waypoints',
                  'aliengo_dog_stand_begin_to_manipulate'),
    'franka_0': (PICKS[1], PLACES[1], GOAL, 'franka_open_gripper', 'franka_move_with_waypoints'),
    'quadrotor_0': FLIGHT + ('quadrotor_set_attached_prim_path', 'quadrotor_detach_prim_path'),
}
SOURCES = dict(rgb='robot_mounted_rgb', sim_step='execution_runner.completed_steps',
               gripper='gripper.get_joint_positions', ids='dispatcher')
IDENTITY = ('episode_id', 'command_id', 'subtask_id')
OFFLINE_SOURCES = dict(SOURCES, rgb='synthetic_rgb', gripper='synthetic_encoder',
                       sim_step='replayed_execution_steps')
# Merom controller defaults in unitree_arm.py and franka_agent.py. These
# distinguish motion from no motion, never certify contact or a secure grasp.
FINGERS = {'aliengo_0': ('rad', 1, -math.pi/2, 0.), 'franka_0': ('m', 2, .04, .025)}


def require(condition, why):
    if not condition:
        raise ValueError(why)


def identity(context, agent, skill):
    keys = {k: context[k] for k in IDENTITY}
    require(all(type(v) is str and re.fullmatch(r'[a-zA-Z0-9_.-]{1,128}', v)
                for v in keys.values()), 'Invalid opaque identifier')
    require(skill in SKILLS.get(agent, ()), 'Unknown Merom skill')
    return dict(keys, agent=agent, skill=skill)


def sources(mode):
    require(mode in ('isaac', 'offline_replay'), 'Unknown acquisition mode')
    return dict(SOURCES if mode == 'isaac' else OFFLINE_SOURCES)


def digest(value):
    return hashlib.sha256(json.dumps(value, allow_nan=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def readings(agent, values):
    if agent not in FINGERS or values is None:
        return None
    unit, count, _, _ = FINGERS[agent]
    require(len(values) == count and all(type(x) in (float, int) and math.isfinite(x)
            and abs(x) <= (3.2 if unit == 'rad' else .1) for x in values), 'Invalid joint reading')
    return dict(unit=unit, positions=list(values))


def actuator_agreement(packet):
    """Return whether the encoder motion supports the expected gripper action."""
    fn = packet['skill']
    sample = packet['feedback']['after']
    if sample is None or fn not in PICKS + PLACES:
        return None
    _, _, opened, closed = FINGERS[packet['agent']]
    closure = [(x-opened)/(closed-opened) for x in sample['positions']]
    if max(closure) <= .10:
        return fn in PLACES
    if min(closure) >= .25:
        return fn in PICKS
    return None


def fuse(packet, visual):
    require(visual in STATES, 'Invalid visual prediction')
    support = actuator_agreement(packet)
    conflict = (support is not None and visual != 'unknown'
                and support != (visual == 'succeeded'))
    return dict(state='unknown' if conflict else visual,
                conflict=conflict, actuator_support=support)


def fuse_wrist(packet, visual, geometry):
    """A closed jaw or a plausible depth patch alone never authorizes transport."""
    require(packet['skill'] in PICKS and geometry in STATES, 'Invalid wrist observation')
    result = fuse(packet, visual)
    if visual != 'unknown' and geometry != 'unknown' and visual != geometry:
        result['conflict'] = True
    if (visual != geometry or result['conflict'] or
            (visual == 'succeeded' and result['actuator_support'] is not True)):
        result['state'] = 'unknown'
    return result


def hand_gate(packet, output, geometry, jaw, final=False):
    """Use the lift-end encoder for motion decisions. Require terminal agreement too."""
    sample = readings(packet['agent'], jaw)
    at_lift = dict(packet, feedback=dict(packet['feedback'], after=sample))
    early = fuse_wrist(at_lift, output['visual'], geometry['state'])
    if final:
        gate = fuse_wrist(packet, output['visual'], geometry['state'])
        if early['actuator_support'] is not True and gate['state']=='succeeded':
            gate['state'] = 'unknown'
            gate['conflict'] = early['conflict']
        return gate
    # A new endpoint can resolve a missing final patch, never a missing
    # closure or mid-lift, an observed slip or a broken calibration.
    observable = geometry['state']=='succeeded' or (
        geometry['reason'] in ('missing_support','missing_surface') and
        len(geometry.get('measurements', []))==2)
    return (early['state']=='unknown' and early['actuator_support'] is True
            and not early['conflict'] and output['reason']!='model_error'
            and output['visual']!='failed' and observable)


def should_observe(packet, decision):
    if decision.get('reason') == 'no_pick_step':
        return False
    if 'sequence' in packet:
        return (packet['skill'] in PICKS and decision['state'] == 'unknown'
                and decision['reason'] != 'model_error' and decision['image_count'] == 3
                and len(packet['sequence']['trials']) == 2)
    return (decision['state'] == 'unknown' and
            decision.get('reason') != 'model_error' and
            packet['skill'] in VISUAL_SKILLS and
            packet['feedback']['end_step'] > packet['feedback']['start_step'] and
            len(packet['images']) == 2 and all(packet['images']))


def visual_gate(decision):
    """Compact scheduler evidence derived without consulting T3 or its labels."""
    skill = decision['skill']
    pre = decision['prechecks']
    scope = 'payload_retention' if skill in FLIGHT else 'skill_outcome'
    require(skill in VISUAL_SKILLS and decision['scope'] == scope, 'Unexpected visual scope')
    state = decision['state']
    require(state in STATES, 'Invalid visual gate')
    if skill in PRECHECK and (not pre or pre[-1]['state'] != 'succeeded'):
        scope = 'precondition'
        state = pre[-1]['state'] if pre else 'unknown'
    return dict(command_id=decision['command_id'], state=state, scope=scope)


def labels(item):
    """Labels are evaluated independently of RGB or predictions, including on failure."""
    info, status = item['info'], item['status']
    outcome = status
    if (item['steps_used'] == 0 or 'source_observation' in info) and not info.get('execution_started'):
        outcome = 'not_evaluated'
    result = dict(skill_outcome=outcome)
    if item['skill'] in FLIGHT:
        proof = info.get('verification', {})
        drift = proof.get('max_payload_drift_m')
        inside = proof.get('basket', {}).get('inside')
        samples = proof.get('payload_samples', 0)
        label = 'unknown'
        if outcome == 'not_evaluated':
            label = outcome
        elif inside is False or (drift is not None and drift > POLICY['basket']['flight_drift_m']):
            label = 'failed'
        elif (outcome == 'succeeded' and inside is True and drift is not None and samples >= item['steps_used'] > 0
              and proof.get('measured_holder') == 'quadrotor_0'):
            label = 'succeeded'
        result['payload_retention'] = label
    return result
