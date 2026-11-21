"""PlatoonTinkerDataloader: shuffled passes read as one sequence, so no row is left out of every epoch."""

from collections import Counter

import pytest
from datasets import Dataset

from platoon.train.tinker.rl import PlatoonTinkerDataloader

ROWS, BATCH = 6542, 512  # the SWE-rebench training set and batch size: 12 whole batches, 398 rows left over


def dataset(n=ROWS):
    return Dataset.from_dict({"i": list(range(n)), "text": [f"task {i}" for i in range(n)]})


def old_batch(data, batch_size, batch_num, shuffle_seed=42, drop_last=True):
    """The loader before this change: one shuffle, cut into batches, the same every epoch."""
    if shuffle_seed is not None:
        data = data.shuffle(seed=shuffle_seed)
    batched = data.batch(batch_size=batch_size, drop_last_batch=drop_last)
    batch = batched[batch_num % len(batched)]
    keys = list(batch)
    return [{k: batch[k][i] for k in keys} for i in range(len(batch[keys[0]]))]


def ids(batch):
    return [row["i"] for row in batch]


def test_first_epoch_is_unchanged():
    data = dataset()
    loader = PlatoonTinkerDataloader(data, BATCH)
    assert len(loader) == ROWS // BATCH == 12
    for b in range(12):
        assert loader.get_batch(b) == old_batch(data, BATCH, b)


def test_leftover_rows_start_the_next_epoch():
    loader = PlatoonTinkerDataloader(dataset(), BATCH)
    epoch0 = [i for b in range(12) for i in ids(loader.get_batch(b))]
    epoch1 = [i for b in range(12, 24) for i in ids(loader.get_batch(b))]
    left_out = set(range(ROWS)) - set(epoch0)
    assert len(left_out) == ROWS - 12 * BATCH == 398
    assert set(epoch1[:398]) == left_out  # epoch 1 starts with the rows epoch 0 left out
    assert set(epoch0) | set(epoch1) == set(range(ROWS))
    assert epoch1 != epoch0[: len(epoch1)]  # and is ordered differently


def test_every_row_is_drawn_equally_often():
    loader = PlatoonTinkerDataloader(dataset(), BATCH)
    counts = Counter(i for b in range(12 * 9) for i in ids(loader.get_batch(b)))
    assert set(counts) == set(range(ROWS))
    assert max(counts.values()) - min(counts.values()) <= 1
    # A row repeats within a batch only in a batch that straddles two passes (its end, then the next one's
    # start), as in upstream's ShuffledPasses: about 398 * 114 / 6542 ~ 7 rows, once an epoch.
    for b in range(12 * 9):
        start, end = b * BATCH, (b + 1) * BATCH - 1
        repeats = BATCH - len(set(ids(loader.get_batch(b))))
        if start // ROWS == end // ROWS:
            assert repeats == 0
        else:
            assert repeats <= 25


def test_a_batch_depends_only_on_its_number():
    first = PlatoonTinkerDataloader(dataset(), BATCH)
    for b in range(40):
        first.get_batch(b)
    resumed = PlatoonTinkerDataloader(dataset(), BATCH)  # a run resumed at batch 37
    for b in (37, 38, 13, 100):
        assert resumed.get_batch(b) == first.get_batch(b)


def test_unshuffled_loader_is_unchanged():
    data = dataset(10)
    loader = PlatoonTinkerDataloader(data, batch_size=1, shuffle_seed=None, drop_last=False)
    assert len(loader) == 10
    for b in range(25):
        assert loader.get_batch(b) == old_batch(data, 1, b, shuffle_seed=None, drop_last=False)


def test_without_drop_last_each_epoch_is_one_whole_pass():
    loader = PlatoonTinkerDataloader(dataset(10), batch_size=4, drop_last=False)
    assert len(loader) == 3
    epochs = [[ids(loader.get_batch(e * 3 + b)) for b in range(3)] for e in range(3)]
    for epoch in epochs:
        assert [len(b) for b in epoch] == [4, 4, 2]
        assert sorted(i for b in epoch for i in b) == list(range(10))
    assert epochs[0] != epochs[1]


def test_a_dataset_smaller_than_a_batch_is_refused():
    with pytest.raises(ValueError):
        PlatoonTinkerDataloader(dataset(10), batch_size=16)
