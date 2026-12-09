import importlib.util
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / 'scripts/multiplex_overlay_diag.py'
_spec = importlib.util.spec_from_file_location('multiplex_overlay_diag', _p)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_overlay_rr_rank1_insertion():
    assert mod.overlay_rr(0.0, True, False, 1) == 1.0        # rescues an absent truth
    assert mod.overlay_rr(1.0, False, False, 1) == 0.5       # a wrong hit pushes a correct rank 1 down
    assert mod.overlay_rr(0.25, False, False, 1) == 0.2      # truth at 4 goes to 5
    assert mod.overlay_rr(0.0, False, False, 1) == 0.0
    assert mod.overlay_rr(1.0, False, True, 1) == 1.0        # the hit already is the rank 1: no change


def test_overlay_rr_rank2_and_none():
    assert mod.overlay_rr(1.0, False, False, 2) == 1.0       # rank 1 is untouched by a rank-2 insertion
    assert mod.overlay_rr(0.5, False, False, 2) == 1 / 3
    assert mod.overlay_rr(0.1, True, False, 2) == 0.5
    assert mod.overlay_rr(1.0, True, False, 2) == 1.0
    assert mod.overlay_rr(0.5, False, False, None) == 0.5


def test_slot_of():
    assert mod.slot_of(0.85, 5, 0.5, 0.80, 0.72, 4, 0.90) == 1
    assert mod.slot_of(0.75, 5, 0.5, 0.80, 0.72, 4, 0.90) == 2
    assert mod.slot_of(0.70, 5, 0.5, 0.80, 0.72, 4, 0.90) is None
    assert mod.slot_of(0.95, 3, 0.5, 0.80, 0.72, 4, 0.90) is None   # too few matched peaks
    assert mod.slot_of(0.95, 6, 0.92, 0.80, 0.72, 4, 0.90) is None  # own library already matches strongly
    assert mod.slot_of(float('nan'), 0, 0.0, 0.80, 0.72, 4, 0.90) is None
