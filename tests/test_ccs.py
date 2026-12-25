"""A CCS Liberty is timed from its NLDM tables: the timer says so (TimingResult.limitations) and is not exact. An NLDM
library says nothing, whatever other groups (noise, driver waveforms) it has."""
import json
import os
import shutil
import tempfile
import unittest
import warnings

from common import attar, need
from attar.io import liberty
from test_rc_units import DEF, LEF, liberty_text

CURRENT = '''output_current_rise () { vector (cc) { reference_time : 0.01 ; index_1 ("0.01") ; index_2 ("0.001") ;
              index_3 ("0.01, 0.02") ; values ("0.1, 0.2") ; } }'''
RECEIVER = 'receiver_capacitance1_rise (d2) { values ("0.002, 0.002", "0.002, 0.002") ; }'
NOT_CCS = 'ccsn_first_stage () { is_needed : true ; } propagated_noise_high () { vector (n) { values ("0.1") ; } }'
RC = 'set_layer_rc -layer met1 -resistance 1e-3 -capacitance 1e-4\nset_wire_rc -layer met1\n'
SDC = 'create_clock -name c -period 1\nset_input_delay 0.1 -clock c [get_ports in]\nset_output_delay 0.1 -clock c [get_ports out]\n'


def _liberty(group):
    """The library with one more group in its timing group."""
    text = liberty_text('pf')
    at = text.index('timing () {') + len('timing () {')
    return text[:at] + ' ' + group + text[at:]


class CcsTest(unittest.TestCase):
    def _timing(self, group):
        from attar.eval.timing.ir import attach
        from attar.io.distill import distill
        t = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, t)
        for name, text in (('t.lef', LEF), ('t.def', DEF), ('t.lib', _liberty(group)), ('rc.tcl', RC)):
            with open(os.path.join(t, name), 'w') as f:
                f.write(text)
        lib, ir = os.path.join(t, 't.lib'), os.path.join(t, 'ir')
        distill(os.path.join(t, 't.def'), [os.path.join(t, 't.lef')], ir, lib_paths=[lib])
        attach(ir, [lib], rc_tcl=os.path.join(t, 'rc.tcl'), sdc_text=SDC)
        with open(os.path.join(ir, 'timing.json')) as f:
            source = json.load(f)['sources']['lib'][0]
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            r = attar.load(ir, 'cpu').timing()
        return r, source, [str(x.message) for x in w if 'CCS' in str(x.message)]

    def test_ccs_groups_are_a_limitation(self):
        for group in (CURRENT, RECEIVER):
            r, source, warned = self._timing(group)
            self.assertTrue(source['ccs'])
            self.assertFalse(r.summary()['exact'])
            self.assertEqual([x for x in r.limitations if 'CCS' in x and 't.lib' in x], r.limitations)
            self.assertEqual(len(warned), 1)

    def test_nldm_is_unchanged(self):
        plain, source, warned = self._timing('')
        self.assertNotIn('ccs', source)
        noise, _, _ = self._timing(NOT_CCS)
        ccs, _, _ = self._timing(CURRENT)
        for r in (plain, noise):
            self.assertTrue(r.summary()['exact'], r.limitations)
        self.assertEqual(warned, [])
        self.assertGreater(len(plain.endpoints), 0)
        self.assertEqual(ccs.worst_slack, plain.worst_slack)       # (the NLDM tables' timing)

    def test_the_group_is_seen_anywhere_in_the_file(self):
        text = _liberty(CURRENT)
        cell = text[text.index('cell (INV)'):text.rindex('}')]
        with tempfile.TemporaryDirectory() as t:
            for i, body in enumerate((text, text.replace(cell, cell.replace(CURRENT, '').replace('INV', 'BUF') + cell))):
                p = os.path.join(t, '%d.lib' % i)
                with open(p, 'w') as f:
                    f.write(body)
                self.assertTrue(liberty.read(p)['ccs'])
                self.assertTrue(liberty.read(p, power=True)['ccs'])

    def test_designs_attached_before(self):
        """A design whose timing was attached before the flag existed: by the library's name."""
        d = need('after_fp/orfs_asap7/gcd-ccs')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self.assertFalse(d.timing().summary()['exact'])
        self.assertTrue(need('after_fp/orfs_asap7/gcd').timing().summary()['exact'])


if __name__ == '__main__':
    unittest.main()
