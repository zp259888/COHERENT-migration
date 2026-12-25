"""Strict Franka source-container protocol shared by the client and host audit.

No image processing or simulator imports here. Keep the original observation
intact even when its own fields contradict its proposed verdict.
"""


def _coordinates(values, size):
    return (type(values) is list and len(values) == size and
            all(type(v) in (float, int) and 0 <= v <= 1 for v in values))


def validate_source(output):
    """Validate the complete decoded observation, including the local scope."""
    if type(output) is not dict:
        return False
    keys = {'visual', 'reason', 'source_container', 'visibility', 'apple',
            'source_box', 'scope'}
    if output.get('visual') == 'succeeded':
        keys.add('apple_xy')
        if not _coordinates(output.get('apple_xy'), 2):
            return False
    if set(output) != keys or output['scope'] != 'precondition':
        return False
    reason, box = output['reason'], output['source_box']
    if box is not None and not (_coordinates(box, 4) and box[0] < box[2] and box[1] < box[3]):
        return False
    return (type(reason) is str and 0 < len(reason) <= 300 and reason.isprintable()
            and bool(reason.strip()) and output['visual'] in ('succeeded', 'failed', 'unknown')
            and output['source_container'] in ('uav_tray', 'wicker_only', 'not_visible', 'uncertain')
            and output['visibility'] in ('clear', 'partial', 'occluded', 'unknown')
            and output['apple'] in ('unique', 'empty', 'uncertain'))


def source_state(output):
    """Only the identified, visible source can establish presence or absence."""
    if (not validate_source(output) or output['source_container'] != 'uav_tray'
            or output['visibility'] != 'clear' or output['source_box'] is None):
        return 'unknown'
    if output['visual'] == 'failed' and output['apple'] == 'empty':
        return 'failed'
    if output['visual'] == 'succeeded' and output['apple'] == 'unique':
        left, top, right, bottom = output['source_box']
        x, y = output['apple_xy']
        if left < x < right and top < y < bottom:
            return 'succeeded'
    return 'unknown'
