"""Strict observed-source protocol shared by the client and host audit.

No image processing or simulator imports here. Keep the original observation
intact even when its own fields contradict its proposed verdict.
"""


def _coordinates(values, size):
    return (type(values) is list and len(values) == size and
            all(type(v) in (float, int) and 0 <= v <= 1 for v in values))


def _box(values):
    return (_coordinates(values, 4) and values[0] < values[2] and values[1] < values[3])


def validate_source(output):
    """Validate the complete decoded observation, including the local scope."""
    if type(output) is not dict:
        return False
    keys = {'visual', 'reason', 'source_container', 'visibility', 'target',
            'source_box', 'scope'}
    if output.get('visual') == 'succeeded':
        keys.update(('object_xy', 'object_box'))
        if not (_coordinates(output.get('object_xy'), 2) and _box(output.get('object_box'))):
            return False
    if set(output) != keys or output['scope'] != 'precondition':
        return False
    reason, box = output['reason'], output['source_box']
    if box is not None and not _box(box):
        return False
    return (type(reason) is str and 0 < len(reason) <= 300 and reason.isprintable()
            and bool(reason.strip()) and output['visual'] in ('succeeded', 'failed', 'unknown')
            and output['source_container'] in ('source', 'other', 'not_visible', 'uncertain')
            and output['visibility'] in ('clear', 'partial', 'occluded', 'unknown')
            and output['target'] in ('unique', 'empty', 'uncertain'))


def source_state(output):
    """Only the identified, visible source can establish presence or absence."""
    if (not validate_source(output) or output['source_container'] != 'source'
            or output['visibility'] != 'clear' or output['source_box'] is None):
        return 'unknown'
    if output['visual'] == 'failed' and output['target'] == 'empty':
        return 'failed'
    if output['visual'] == 'succeeded' and output['target'] == 'unique':
        x, y = output['object_xy']
        if all(left < x < right and top < y < bottom for left, top, right, bottom
               in (output['source_box'], output['object_box'])):
            return 'succeeded'
    return 'unknown'
