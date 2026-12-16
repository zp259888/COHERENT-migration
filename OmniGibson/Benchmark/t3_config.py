"""Frozen per-process evaluation contract. The hash travels with each verdict."""
from pathlib import Path
import json
import hashlib

_RAW = Path(__file__).with_name("t3_policy.json").read_bytes()
POLICY = json.loads(_RAW.decode("utf-8"))
POLICY_HASH = hashlib.sha256(_RAW).hexdigest()
VERSION = POLICY["version"]
