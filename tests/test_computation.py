import math
import unittest

from neuro.computation import membrane


def nernst_simple(c_in: float, c_out: float, z: int) -> float:
    """Implements the simplified formula for Nernst potential at body temperature from
    eq. (10) the the compendium for week 2.
    Returns the Nernst potential in mV"""

    C = 61.5  # mV - this is just RT/F at body temperate, times a log 10 conversion factor
    res = (C / z)*math.log10(c_out / c_in)
    return res


class TestMembraneFormulae(unittest.TestCase):
    def setUp(self) -> None:
        self.examples = tuple(membrane.example_electrolytes.values())
        return super().setUp()
    
    def test_nernst_potential(self) -> None:
        for ex in self.examples:
            print(ex)
            res_simple = nernst_simple(ex.c_in, ex.c_out, ex.z)
            res = membrane.nernst_potential(ex.c_in, ex.c_out, ex.z).to("mV").magnitude
            # Check that they're within 1mV of each other
            self.assertAlmostEqual(res, res_simple, delta=1)

    def test_goldman_matches_nernst(self) -> None:
        """Checks that for monovalent single ions, the Goldman equation gives
        the same results as the Nernst equation"""

        for ion in self.examples:
            # It gets tricky for multivalent ions - skip those for now
            if not ion.is_monovalent:
                continue

            E_nernst = ion.E_rev()
            E_ghk = membrane.goldman(ion)
            self.assertEqual(E_ghk, E_nernst)
