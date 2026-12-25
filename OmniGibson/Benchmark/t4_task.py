"""Public names of visual roles, independent of world state and actuator commands.

These names identify what to look for. They never override a scene, redispatch
a skill, carry a pose, or assert that the requested object actually exists.
"""
import os


# Defaults for the bundled benchmark. Keep scene descriptions here, separate
# from the shared observation schema, motion logic and recognition criteria.
DEFAULT_TASK = {
    'target': '苹果',
    'pick_support': '桌面',
    'source': '无人机携带的敞口载篮',
    'destination': '藤编篮',
}


def task_from_env(key=None):
    """Read just four public noun phrases. Never serialize the environment."""
    task = {}
    secret = key or os.environ.get('COHERENT_VLM_API_KEY')
    for role, default in DEFAULT_TASK.items():
        text = os.environ.get('COHERENT_T4_' + role.upper()) or default
        # Exclude coordinate lists, scene paths, messages, structured fields,
        # line breaks and credential-like tokens. Never echo rejected content.
        if (not 1 <= len(text) <= 60 or text.strip() != text
                or not any(c.isalpha() for c in text)
                or any(not (c.isalpha() or c in ' -·') for c in text)
                or (secret and secret in text)):
            raise ValueError('invalid_task_label')
        task[role] = text
    return task
