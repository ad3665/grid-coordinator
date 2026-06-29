"""Input validation (L1 in the safety stack)."""
from __future__ import annotations

import math
import time
from typing import Dict

from ..simulator import SubstationTelemetry


class TelemetryValidationError(Exception):
    pass


def validate_telemetry(t: Dict[str, SubstationTelemetry], max_age_sec: float = 5.0) -> None:
    now = time.time()
    for s, st in t.items():
        if math.isnan(st.load_mw) or math.isinf(st.load_mw):
            raise TelemetryValidationError(f"{s}: NaN/inf load")
        if not (0 < st.load_mw < 1000):
            raise TelemetryValidationError(f"{s}: load out of range ({st.load_mw})")
        if not (0.7 < st.voltage_pu < 1.3):
            raise TelemetryValidationError(f"{s}: voltage out of range ({st.voltage_pu})")
        if not (59 < st.frequency_hz < 61):
            raise TelemetryValidationError(f"{s}: frequency out of range ({st.frequency_hz})")
        if now - st.timestamp > max_age_sec:
            raise TelemetryValidationError(f"{s}: stale telemetry ({now - st.timestamp:.1f}s old)")
