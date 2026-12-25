"""Robot-only contact reporting with separate load, warm-up and control phases.

The first get_rigid_body_raw_data can change a dynamic-control body handle
(see omnigibson/prims/rigid_prim.py). Complete it during health, before
refreshing body handles and validating the arm. Never warm up inside a pick.
"""

_FINGERS = {
    'aliengo_0': ('gripperStator', 'gripperMover'),
    'franka_0': ('panda_leftfinger', 'panda_rightfinger'),
}


class FingerContactError(ValueError):
    """Missing or invalid robot tactile readings must not imply no touch."""


def _paths(agent):
    name = getattr(agent, 'name', None)
    if name not in _FINGERS or str(getattr(agent, 'prim_path', '')) != '/World/' + name:
        raise FingerContactError('unknown_finger_mount')
    return tuple(str(agent.prim_path) + '/' + finger for finger in _FINGERS[name])


def invalidate_finger_contacts(agent):
    """Called before a simulation reset or refresh, including failed warmups."""
    agent._t4_finger_binding = None


def _report(agent, paths, warmed):
    return dict(agent=agent.name, paths=list(paths), configured=True, warmed=warmed,
                generation=agent._t4_finger_generation)


def configure_finger_contacts(agent):
    """Load phase only. Author missing report APIs before physics starts."""
    import omni.usd
    from pxr import PhysxSchema
    invalidate_finger_contacts(agent)
    agent._t4_finger_paths = None
    agent._t4_finger_generation = getattr(agent, '_t4_finger_generation', 0) + 1
    paths = _paths(agent)
    stage = omni.usd.get_context().get_stage()
    schema = PhysxSchema.PhysxContactReportAPI
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise FingerContactError('invalid_finger_link: ' + path)
        report = schema(prim) if prim.HasAPI(schema) else schema.Apply(prim)
        if not report:
            raise FingerContactError('finger_report_unavailable: ' + path)
        if report.GetThresholdAttr().Get() != 0.:
            if report.CreateThresholdAttr().Set(0.) is False:
                raise FingerContactError('finger_threshold_unavailable: ' + path)
    agent._t4_finger_paths = paths
    return _report(agent, paths, False)


def _touch(sensor, path):
    # Never decode a contact pair or expose the other body's identity.
    try:
        return len(sensor.get_rigid_body_raw_data(path)) > 0
    except Exception as exc:
        raise FingerContactError('finger_contact_read_failed: ' + path) from exc


def warm_finger_contacts(agent):
    """Health phase only. Bind atomically after both robot paths have been read."""
    invalidate_finger_contacts(agent)
    paths = _paths(agent)
    if getattr(agent, '_t4_finger_paths', None) != paths:
        raise FingerContactError('finger_contacts_not_configured')
    import omni.usd
    from omni.isaac.sensor import _sensor
    from pxr import PhysxSchema
    stage = omni.usd.get_context().get_stage()
    sensor = _sensor.acquire_contact_sensor_interface()
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid() or not prim.HasAPI(PhysxSchema.PhysxContactReportAPI):
            raise FingerContactError('finger_report_unavailable: ' + path)
        _touch(sensor, path)
    # A new binding object invalidates closures from previous episodes,
    # even when Isaac returns the same contact interface across resets.
    agent._t4_finger_binding = (paths, sensor)
    return _report(agent, paths, True)


def finger_contact_reader(agent, fingers):
    """Control phase. Only allow access to two previously warmed finger bits."""
    paths = _paths(agent)
    fingers = tuple(fingers)
    binding = getattr(agent, '_t4_finger_binding', None)
    if fingers != _FINGERS[agent.name] or binding is None or binding[0] != paths:
        raise FingerContactError('finger_contacts_not_ready')

    def read():
        if getattr(agent, '_t4_finger_binding', None) is not binding or paths != _paths(agent):
            raise FingerContactError('stale_finger_reader')
        try:
            return [name for name, path in zip(fingers, paths) if _touch(binding[1], path)]
        except FingerContactError:
            invalidate_finger_contacts(agent)
            raise

    return read
