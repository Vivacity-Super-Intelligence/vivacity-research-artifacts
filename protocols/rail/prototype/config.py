import hashlib
import json
from pathlib import Path
from types import MappingProxyType

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "configurations" / "protocol.json"
CONFIG = MappingProxyType(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
DT = CONFIG["step_s"]
STRIDE = CONFIG["sample_stride"]
STEPS = round(CONFIG["duration_s"] / DT)
CREDITS = CONFIG["acquisition_credits"]
PRICE = CONFIG["credits_per_reset"]
SCALES = tuple(CONFIG["normalization"].values())
UNITS = tuple(CONFIG["sensor_units"].items())
PREDICTOR_VERSION = "bounded-slide-1"
SIMULATOR_VERSION = "v2-rail-native-1"
GRADER_VERSION = "private-trajectory-1"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
