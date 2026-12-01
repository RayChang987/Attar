"""RC script units: set_layer_rc / set_wire_rc values are in OpenSTA's user units (the first Liberty file's), so a
platform whose Liberty capacitance unit is pF (SKY130) must have its wire capacitance scaled to the timer's fF."""
import os
import tempfile
import unittest

from common import attar  # noqa: F401
from attar.timing.ir import rc_units, read_rc_tcl

SKY130_LIKE = """\
set_layer_rc -layer met1 -resistance 8.929e-04 -capacitance 1.72e-04
set_layer_rc -layer met2 -resistance 8.929e-04 -capacitance 1.30e-04
set_layer_rc -via via -resistance 4.5e-03
set_wire_rc -signal -layer met2
set_wire_rc -clock -layer met1
"""


class RcUnitsTest(unittest.TestCase):
    def _read(self, text):
        with tempfile.NamedTemporaryFile('w', suffix='.tcl', delete=False) as f:
            f.write(text)
        try:
            return read_rc_tcl(f.name)
        finally:
            os.remove(f.name)

    def test_pf_caps_become_ff(self):
        rc = rc_units(self._read(SKY130_LIKE), 1000.0)                  # capacitive_load_unit (1, pf)
        self.assertAlmostEqual(rc['layer']['met1'][1], 0.172)
        self.assertAlmostEqual(rc['signal'][1], 0.130)
        self.assertAlmostEqual(rc['clock'][1], 0.172)
        self.assertAlmostEqual(rc['signal'][0], 8.929e-04)              # resistances untouched (kohm)
        self.assertAlmostEqual(rc['via']['via'], 4.5e-03)

    def test_ff_libraries_unchanged(self):
        a = self._read(SKY130_LIKE)
        b = rc_units(self._read(SKY130_LIKE), 1.0)                      # ASAP7 / Nangate45: fF already
        self.assertEqual(a, b)

    def test_no_script(self):
        self.assertIsNone(rc_units(None, 1000.0))


if __name__ == '__main__':
    unittest.main()
