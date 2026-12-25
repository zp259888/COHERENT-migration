"""Merom's fixed nine-action itinerary with vision-supplied pick coordinates.

Robot localization in Isaac is simulated by each robot's own base link.
The sender also receives the UAV's base pose for rendezvous and loading.
The coffee-table search station, landing zones and final bin are known map
features. None of these indicate whether an apple is present or held.
"""
from copy import copy
from types import SimpleNamespace

import numpy as np


DOG, UAV, ARM = 'aliengo_0', 'quadrotor_0', 'franka_0'
APPLE, BIN = 'apple_agveuv_0', 'wicker_basket_dgkhyn_0'
COFFEE, TABLE = 'coffee_table_fqluyq_0', 'breakfast_table_skczfi_0'
FLOOR = 'living_room_0_floor'
DESTINATION = 'breakfast_table_' + BIN + '-p1'
ROUTE_SOURCES = dict(
    itinerary='Merom_1_int_Task1_TextPlanList',
    observation_station='nearbypose[{}][0]'.format(COFFEE),
    rendezvous='nearbypose[landpoint-{}]'.format(FLOOR),
    flight='nearbypose[{0}], landpose[{0}]'.format(TABLE),
    destination='putpose[{}]'.format(DESTINATION),
    robot_localization='own simulated base and arm-base link poses',
    shared_localization='UAV base pose for rendezvous and loading',
    pick_position='required from robot RGB and depth at dispatch')

# Only these calls to the publisher's expansion helpers are permitted. In
# particular, never call translate(), which unconditionally loads world state.
_METHODS = {
    (DOG, 'movetowards', APPLE): 'movetowards2Simaction',
    (DOG, 'grab', APPLE): 'grab2Simaction',
    (DOG, 'movetowards', UAV): 'movetowards2Simaction',
    (DOG, 'putintobasket', (APPLE, UAV)): 'putintobasket2Simaction',
    (UAV, 'takeoff_from', ''): 'takeoff2Simaction',
    (UAV, 'movetowards', TABLE): 'movetowards2Simaction',
    (UAV, 'land_on', TABLE): 'land2Simaction',
    (ARM, 'grabfrombasket', (APPLE, UAV)): 'grabfrombasket2Simaction',
    (ARM, 'puton', DESTINATION): 'puton2Simaction',
}


def _pose(sample):
    position, wxyz = (np.asarray(v, dtype=float) for v in sample)
    if (position.shape != (3,) or wxyz.shape != (4,) or not np.isfinite(position).all()
            or not np.isfinite(wxyz).all() or abs(np.linalg.norm(wxyz) - 1.) > .02):
        raise ValueError('Invalid robot localization')
    return position.tolist() + wxyz[[1, 2, 3, 0]].tolist()


def visual_translate(translator, text_action, agent_map):
    """Expand one action. A pick batch cannot run until its RGB-D fix is added."""
    actor, operation, target = text_action
    key = (actor, operation, tuple(target) if isinstance(target, list) else target)
    if translator.task_name != 'Merom_1_int_Task1' or key not in _METHODS:
        raise ValueError('Unsupported visual route action')

    # Use a disposable instance with a reduced map and no cached object poses.
    route = copy(translator)
    task = translator.task
    route.task = SimpleNamespace(
        agent_name_list=task.agent_name_list, room_name_list=(),
        nearbypose={COFFEE: task.nearbypose[COFFEE][:1],
                    'landpoint-' + FLOOR: task.nearbypose['landpoint-' + FLOOR],
                    TABLE: task.nearbypose[TABLE]},
        landpose={name: task.landpose[name] for name in (FLOOR, TABLE)},
        putpose={DESTINATION: task.putpose[DESTINATION]})
    state = route.worldstate = {}
    if operation not in ('takeoff_from', 'land_on'):
        state[actor] = _pose(agent_map[actor].get_curr_position_orientation())
    if operation in ('grab', 'putintobasket'):
        state[DOG] += _pose(agent_map[DOG].get_arm_base_position_orientation())
    if target == UAV or operation == 'putintobasket':
        state[UAV] = _pose(agent_map[UAV].get_curr_position_orientation())
    if operation == 'movetowards' and target == APPLE:
        # Go to the declared observation station even if no object is present.
        target = COFFEE
    if operation == 'puton':
        state[BIN] = None  # puton2Simaction resolves a support by name only.
    picking = operation in ('grab', 'grabfrombasket')
    if picking:
        # The publisher indexes three entries to construct its pick template.
        # A non-numeric marker ensures no fabricated waypoint can be executed.
        state[APPLE] = (None, None, None)
    batches = getattr(route, _METHODS[key])(actor, operation, target)
    if picking:
        picks = [batch[actor][1] for batch in batches if batch[actor]
                 and batch[actor][0] in ('aliengo_arm_pick', 'franka_pick')]
        if len(picks) != 1 or picks[0].pop('waypoint_pos', None) != [[None, None, None]]:
            raise ValueError('Unexpected visual pick template')
    return batches
