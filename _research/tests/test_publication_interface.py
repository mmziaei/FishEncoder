"""Safe publication interface tests; no GPU or original dataset required."""
import tempfile
import unittest
from pathlib import Path
from publication.common import ROOT, verify_sources, verify_data
from publication.commands import build

class PublicationInterface(unittest.TestCase):
    def test_source_bytes(self):
        self.assertEqual(verify_sources(),80)
    def test_data_missing_fails(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):verify_data(d)
    def test_commands_are_isolated_and_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'archive';data=root/'data';work=Path(d)/'new runs'
            for phase in ('plan','train','test'):
                c=build(root,data,work,'cuda:0',2,'0',None,phase)
                for argv in c.values():
                    self.assertTrue(any(str(work) in a for a in argv))
                    self.assertNotIn('--allow-bounded-reproduction',argv)
                self.assertEqual(work.exists(),False)
            with self.assertRaises(RuntimeError):build(root,data,root/'outputs'/'new','cuda:0',2,'0',None,'plan')
            with self.assertRaises(RuntimeError):build(root,data,ROOT/'new','cuda:0',2,'0',None,'plan')
