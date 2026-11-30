# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Generic TAR samples: write, index, stage, produce and consume with a bitwise check; registry."""

from __future__ import annotations

import io
import tarfile

import numpy as np
import pytest
from fixtures.formats import DelayedFormat
from fixtures.harness import Geometry, Reference, compare_loans, make_producer

from airdream_train.core.index import RunIndex
from airdream_train.core.rates import RateController
from airdream_train.core.sampler import Unit
from airdream_train.core.staging import PackStager
from airdream_train.datasets import get_format
from airdream_train.datasets.tarsamples import TarSampleFormat, build_tar_index, write_shards
from airdream_train.pipeline.schema import Field, SampleSchema
from airdream_train.pipeline.testing import ArrayConsumer

SCHEMA = SampleSchema((
    Field("image", (6, 5, 3), "uint8"),
    Field("label", (), "int64", -1),
    Field("features", (4,), "float32"),
    Field("valid", (2,), "bool", False),
))


def _sample(number: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(number)
    return {
        "image": rng.integers(0, 256, (6, 5, 3), dtype=np.uint8),
        "label": np.int64(number * 7 - 3),
        "features": rng.standard_normal(4).astype(np.float32),
        "valid": np.array([number % 2 == 0, number % 3 == 0]),
    }


def _shards(root, count=90, target=40_000):
    archive = root / "archive"
    paths = write_shards((_sample(number) for number in range(count)), archive / "train", SCHEMA, target)
    return archive, paths


def test_shards_roll_over_at_the_target_and_index_one_segment_each(tmp_path):
    archive, paths = _shards(tmp_path)
    assert len(paths) > 3 and [path.name for path in paths][:2] == ["shard-000000.tar", "shard-000001.tar"]
    assert all(path.stat().st_size <= 40_000 + 10_240 for path in paths)
    with tarfile.open(paths[0]) as shard:
        names = shard.getnames()
    assert names[:4] == [f"000000000000.{name}.npy" for name in SCHEMA.names]
    index = build_tar_index(paths, archive, source=lambda relative: relative.split("/")[0], schema=SCHEMA)
    assert sum(pack.sample_count for pack in index.packs) == 90
    assert {pack.source for pack in index.packs} == {"train"}
    assert index.packs[0].pack_id == "train/shard-000000" and index.packs[0].relative_path.endswith(".tar")
    assert all(pack.segment_count == 1 for pack in index.packs)
    path = tmp_path / "run.index"
    assert RunIndex.load(path, index.write(path)).packs == index.packs
    again = build_tar_index(paths, archive, source="train")
    assert again.digest == index.digest


def test_reader_decodes_every_sample_bitwise(tmp_path):
    archive, paths = _shards(tmp_path, count=12, target=1 << 30)
    index = build_tar_index(paths, archive)
    pack = index.packs[0]
    fmt = TarSampleFormat(SCHEMA.to_dict())
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    reserved = []
    fmt.prepare(pack, archive / pack.relative_path, prepared, reserved.append)
    assert reserved and reserved[0] > 0
    reader = fmt.open(pack, archive / pack.relative_path, prepared)
    try:
        unit = Unit(pack.pack_id, pack.source, 0, 0, 1, 4, 3, 0, 0)
        out = SCHEMA.empty(4)
        reader.decode(unit, out)
        assert reader.valid_targets(unit) == 4
        for row, number in enumerate(unit.samples()):
            for name, value in _sample(number).items():
                assert np.asarray(value).tobytes() == out[name][row].tobytes()
        with pytest.raises(ValueError, match="outside shard"):
            reader.decode(Unit(pack.pack_id, pack.source, 0, 0, 10, 2, 3, 0, 0), SCHEMA.empty(2))
    finally:
        reader.close()


def test_shard_validation_rejects_foreign_members_and_wrong_schemas(tmp_path):
    archive, paths = _shards(tmp_path, count=3, target=1 << 30)
    other = SampleSchema((Field("image", (6, 5, 3), "uint8"),))
    with pytest.raises(ValueError, match="has fields"):
        build_tar_index(paths, archive, schema=other)
    wrong = SampleSchema((*SCHEMA.fields[:2], Field("features", (5,), "float32"), SCHEMA.fields[3]))
    index = build_tar_index(paths, archive)
    pack = index.packs[0]
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    with pytest.raises(ValueError, match="expected"):
        TarSampleFormat(wrong).prepare(pack, archive / pack.relative_path, prepared, lambda size: None)
    bad = archive / "bad.tar"
    with tarfile.open(bad, "w", format=tarfile.USTAR_FORMAT) as shard:
        info = tarfile.TarInfo("notes.txt")
        info.size = 2
        shard.addfile(info, io.BytesIO(b"hi"))
    with pytest.raises(ValueError, match="unexpected member"):
        build_tar_index([bad], archive)
    with pytest.raises(ValueError, match="inside the archive root"):
        build_tar_index(paths, tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="shape"):
        write_shards([{**_sample(0), "features": np.zeros(3, np.float32)}], tmp_path / "x", SCHEMA)


def test_write_index_stage_produce_and_consume_bitwise(tmp_path):
    archive, paths = _shards(tmp_path)
    index = build_tar_index(paths, archive, source="train", schema=SCHEMA)
    geometry = Geometry(window=3, lookahead=2, batch_units=4, accumulation=2)
    fmt = get_format("tarsamples", {"schema": SCHEMA.to_dict()})
    assert isinstance(fmt, TarSampleFormat)
    starts, total = {}, 0
    for pack in index.packs:
        starts[pack.pack_id] = total
        total += pack.sample_count
    rows_checked = []
    first_loan = {}

    def written(loan) -> None:
        if not first_loan:
            first_loan.update(update=loan.update, valid=loan.valid_targets, counts=loan.anchor_counts,
                              arrays={name: array.copy() for name, array in loan.arrays.items()})
        # Independently of every reader: each loan row equals the written sample.
        for micro, ids in enumerate(loan.sample_ids):
            for row, (pack_id, segment, sample, _) in enumerate(ids):
                assert segment == 0
                expected = _sample(starts[pack_id] + sample)
                for name in SCHEMA.names:
                    assert loan.arrays[name][micro, row].tobytes() == np.asarray(expected[name]).tobytes()
                rows_checked.append((pack_id, sample))

    reference = Reference(fmt, index, archive, geometry, tmp_path / "reference")
    try:
        with make_producer(DelayedFormat(fmt, seed=3), index, archive, tmp_path / "scratch", geometry) as producer:
            start = producer.cursor
            compare_loans(producer, reference, 15, inspect=written)
        # The in-process ArrayConsumer serves the identical first loan to backend tests.
        expected, _ = reference.updates(start, 1)
        device = expected[0][0]
        consumer = ArrayConsumer(lambda update: (device["arrays"], device["targets"], tuple(device["counts"])),
                                 start=1)
        loan = consumer.acquire()
        assert (loan.update, loan.valid_targets, loan.anchor_counts) == (
            first_loan["update"], first_loan["valid"], first_loan["counts"])
        for name, array in first_loan["arrays"].items():
            assert loan.arrays[name].shape == array.shape and loan.arrays[name].tobytes() == array.tobytes()
        loan.release()
        consumer.close()
    finally:
        reference.close()
    assert len(rows_checked) == 15 * 2 * 4 and len(set(rows_checked)) > 45

    stager_root = tmp_path / "direct"
    with PackStager(archive, stager_root, 10 * sum(p.size for p in index.packs),
                    RateController(1, 20_000_000_000)) as stager:
        pack = index.packs[1]
        staged = stager.submit(pack).result()
        prepared = tmp_path / "prepared-direct"
        prepared.mkdir()
        fmt.prepare(pack, staged, prepared, lambda size: None)
        reader = fmt.open(pack, staged, prepared)
        out = SCHEMA.empty(pack.sample_count)
        reader.decode(Unit(pack.pack_id, pack.source, 0, 0, 0, pack.sample_count, 1, 0, 0), out)
        reader.close()
    for row in range(pack.sample_count):
        expected = _sample(starts[pack.pack_id] + row)
        for name in SCHEMA.names:
            assert np.asarray(expected[name]).tobytes() == out[name][row].tobytes()


def test_registry_builds_named_and_referenced_formats():
    fmt = get_format("tarsamples", {"schema": SCHEMA.to_dict()})
    assert fmt.schema() == SCHEMA and fmt.name == "tarsamples"
    toy = get_format("fixtures.formats:ToyFormat")
    assert toy.name == "toy"
    airdream = get_format("airdream", {"profile": {"height": 32, "width": 48}})
    assert airdream.schema()["frames"].shape == (3, 2, 32, 48, 3)
    with pytest.raises(ValueError, match="unknown pack format"):
        get_format("no such format")
    with pytest.raises(ModuleNotFoundError):
        get_format("missing_module_for_test:Format")
