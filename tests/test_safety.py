import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from grid_coordinator.safety import safety_check, clamp_to_bounds


def test_safety_check_rejects_out_of_bounds():
    res = safety_check([{"substation": "A", "mw": 5}], {"A": 95})
    assert not res.ok


def test_safety_check_rejects_rate_violation():
    res = safety_check([{"substation": "A", "mw": 70}], {"A": 95})  # delta=25 > 10
    assert not res.ok


def test_safety_check_accepts_in_bounds():
    res = safety_check([{"substation": "A", "mw": 88}], {"A": 95})  # delta=7 OK
    assert res.ok


def test_clamp_to_bounds():
    assert clamp_to_bounds(10) == 40
    assert clamp_to_bounds(200) == 120
    assert clamp_to_bounds(80) == 80
