"""src/train_models.py helpers (the end-to-end training is covered in tests/test_run.py)."""

import pickle

import numpy as np

from src.train_models import _ByteCounter


def test_byte_counter_handles_large_arrays():
    # pickle protocol 5 hands big numpy buffers to write() as PickleBuffer objects (no len());
    # a real random forest on 288k rows hit this.
    big = np.zeros(2_000_000)
    counter = _ByteCounter()
    pickle.dump(big, counter, protocol=pickle.HIGHEST_PROTOCOL)
    assert counter.n == len(pickle.dumps(big, protocol=pickle.HIGHEST_PROTOCOL))
