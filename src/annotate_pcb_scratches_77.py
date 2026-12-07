"""Launch the scratch-only polyline tool for the confirmed 77-image dataset."""

import sys
from pathlib import Path

from annotate_pcb_scratches import main


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT/'datasets/pcb_scratch_v1/camera_scratch_77_20261110_175948_994994_57e8675c'


if __name__ == '__main__':
    sys.exit(main(default_csv=DATASET/'labels.csv',
                  default_annotations=DATASET/'annotations/annotations.json'))
