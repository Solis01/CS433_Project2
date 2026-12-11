"""Run a training script unchanged while logging every index drawn by torch RandomSampler.

Used for the no-curriculum equivalence smoke: old vs new train.py must draw the same PVQD train files.
Usage: P2_SAMPLER_LOG=out.txt python record_sampler.py path/to/train.py <train args...>
"""

import os
import runpy
import sys

from torch.utils.data import RandomSampler

_iter = RandomSampler.__iter__


def _recording_iter(self):
    with open(os.environ["P2_SAMPLER_LOG"], "a") as log:
        for index in _iter(self):
            log.write(f"{index}\n")
            log.flush()
            yield index


RandomSampler.__iter__ = _recording_iter
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
