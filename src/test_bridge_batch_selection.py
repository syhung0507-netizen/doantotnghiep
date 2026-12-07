"""Ensure a new capture batch does not accidentally include older sources."""

import os
import tempfile
import unittest
from pathlib import Path

from build_bridge_v2_candidates import select_sources


class BatchSelectionChecks(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        for index in range(5):
            path=self.root/f'PCB_{index}.bmp'
            path.write_bytes(f'original photo {index}'.encode())
            os.utime(path,(1700000000+index,1700000000+index))

    def test_only_newest_four_are_selected_in_capture_order(self):
        selected=select_sources(self.root,4)
        self.assertEqual([p.name for p in selected],[f'PCB_{i}.bmp' for i in range(1,5)])

    def test_ambiguous_or_invalid_batch_is_rejected(self):
        with self.assertRaises(ValueError):
            select_sources(self.root)
        for number in (0,-1,6):
            with self.assertRaises(ValueError):
                select_sources(self.root,number)

    def test_duplicate_content_is_rejected(self):
        (self.root/'PCB_4.bmp').write_bytes((self.root/'PCB_3.bmp').read_bytes())
        with self.assertRaisesRegex(ValueError,'identical'):
            select_sources(self.root,4)


if __name__=='__main__':
    unittest.main()
