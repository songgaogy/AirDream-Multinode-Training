# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""TorchTrainer on one gloo rank: normalization, skip, resume, loans, host reads and metrics."""

from __future__ import annotations

import copy
import math
import sys
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

import _torch_helpers as helpers

from airdream_train.pipeline.testing import ArrayConsumer
from airdream_train.torch.dist import build_mesh, current
from airdream_train.torch.trainer import TorchOptions, TorchTrainer

HOST_READS = ("item", "tolist", "__bool__", "__float__", "__int__", "__index__", "cpu")


@pytest.fixture(scope="module")
def ctx():
    with helpers.world() as context:
        yield context


@pytest.fixture(scope="module")
def hsdp_ctx(ctx):
    return replace(ctx, parallel="hsdp", mesh=build_mesh(current(), "hsdp"))


def _trainer(ctx, training, make, **kwargs):
    return TorchTrainer(ctx, training, [ArrayConsumer(make)], **kwargs)


def test_normalization_bitwise_equals_reference_loop(ctx):
    """One rank: the library's op sequence equals a plain loop scaling each sum by 1 / count, bitwise."""
    ctx = replace(ctx, accumulation=3, microbatch=4)
    make = helpers.make_data(0, 3, 4, empty_updates=(1,))
    training = helpers.probe_training(3)
    reference = copy.deepcopy(training.model)
    optimizer = torch.optim.SGD(reference.parameters(), lr=helpers.LEARNING_RATE, momentum=0.9)
    trainer = _trainer(ctx, training, make)
    try:
        for update in range(4):
            trainer.step(update)
        metrics = trainer.metrics(flush=True)
        actual = helpers.full_parameters(trainer)
    finally:
        trainer.close()
    loss_total, valid_total = torch.zeros(()), 0
    for update in range(4):
        arrays, valid, _ = make(update)
        valid_total += valid
        if not valid:
            continue
        optimizer.zero_grad(set_to_none=True)
        update_sum = None
        for index in range(3):
            value = helpers.loss_sum(
                reference, {name: torch.from_numpy(array[index]) for name, array in arrays.items()}
            )
            (value * (1 / valid)).backward()
            update_sum = value.detach() if update_sum is None else update_sum + value.detach()
        optimizer.step()
        loss_total += update_sum
    for name, value in reference.named_parameters():
        assert torch.equal(actual[name], value), name
    assert metrics["skipped"] == 1 and metrics["committed"] == 3 and metrics["update"] == 3
    assert metrics["valid_targets"] == metrics["global_valid_targets"] == valid_total
    assert metrics["loss_sum"] == pytest.approx(float(loss_total), rel=1e-6)


def test_normalization_matches_full_batch_oracle(ctx):
    result = helpers.scenario_normalization(ctx)
    assert result["close"], f"max error {result['max_error']} beyond fp32 tolerance"
    assert result["global_valid"] == result["expected_global"]


def test_empty_update_leaves_state_unchanged(ctx):
    result = helpers.scenario_skip(ctx)
    assert result["unchanged"] and result["rng_unchanged"] and result["changed_after"]
    assert (result["committed"], result["skipped"]) == (2, 1)


@pytest.mark.parametrize("empty_first", [False, True], ids=["after-step", "before-any-step"])
def test_save_restore_continues_bitwise(ctx, tmp_path, empty_first):
    result = helpers.scenario_resume(ctx, tmp_path / "generation", empty_first=empty_first)
    assert result["fresh_differs"] and result["restored_equals_saved"]
    assert result["resumed_equals"] and result["lr_equal"]
    assert result["update"] == (0 if empty_first else 2)
    assert result["optimizer_step"] == result["saved_step"] == (0 if empty_first else 3)


def test_generation_layout_and_save_rules(ctx, tmp_path):
    trainer = _trainer(
        ctx, helpers.probe_training(1, scheduler=True), helpers.make_data(0, ctx.accumulation, 3)
    )
    try:
        with pytest.raises(ValueError):
            trainer.save(tmp_path / "early", 0)  # nothing stepped yet
        trainer.step(0)
        with pytest.raises(ValueError):
            trainer.save(tmp_path / "wrong", 1)
        first = trainer.save(tmp_path / "a", 0)
        trainer.step(1)
        second = trainer.save(tmp_path / "b", 1)  # waits for the first save
        assert first.done() and second.result() == tmp_path / "b"
        with pytest.raises(RuntimeError):
            trainer.restore(tmp_path / "a")  # only before the first step
    finally:
        trainer.close()
    assert (tmp_path / "b" / "dcp" / ".metadata").is_file()
    record = torch.load(tmp_path / "b" / "rank-00000.pt", weights_only=True)
    assert record["update"] == 1 and record["generator"].startswith("airdream-train ")
    assert record["scheduler"] is not None and record["optimizer_state"]


def test_stop_vote_is_seen_with_its_update(ctx):
    assert helpers.scenario_stop(ctx)["seen"] == [None, None, None, 3, 3]


@pytest.mark.parametrize("count_lead", [1, 2, 3])
def test_loans_released_after_copy_and_counts_lead(ctx, count_lead):
    result = helpers.scenario_loans(ctx, count_lead)
    events = result["events"]
    acquired = [update for kind, update in events if kind == "acquire"]
    released = [update for kind, update in events if kind == "release"]
    assert acquired == list(range(4 + 1 + count_lead))  # counts posted through u + 1 + k after step(u)
    assert released == list(range(5))  # u + 1 is copied ahead; later loans stay held, uncopied
    for update in released:  # released only after the loan count_lead updates later was acquired
        assert events.index(("release", update)) > events.index(("acquire", update + count_lead))
    unreleased, peak = 0, 0
    for kind, _ in events:
        unreleased += 1 if kind == "acquire" else -1
        peak = max(peak, unreleased)
    assert peak == count_lead + 1
    final = [update for kind, update in result["after_close"] if kind == "release"]
    assert sorted(final) == acquired


@pytest.mark.parametrize("parallel", ["ddp", "hsdp"])
@pytest.mark.parametrize("optimizer", ["sgd", "adamw"])
def test_step_reads_no_device_value(ctx, hsdp_ctx, monkeypatch, parallel, optimizer):
    context = ctx if parallel == "ddp" else hsdp_ctx
    trainer = _trainer(
        context,
        helpers.probe_training(1, optimizer=optimizer, dropout=0.1, scheduler=True),
        helpers.make_data(0, context.accumulation, context.microbatch, empty_updates=(2,)),
    )
    calls = []

    def spy(name):
        original = getattr(torch.Tensor, name)

        def wrapper(self, *args, **kwargs):
            calls.append((name, sys._getframe(1).f_code.co_filename.replace("\\", "/")))
            return original(self, *args, **kwargs)

        return wrapper

    for name in (*HOST_READS, "numpy"):
        monkeypatch.setattr(torch.Tensor, name, spy(name))
    try:
        for update in range(4):
            trainer.step(update)
    finally:
        monkeypatch.undo()
        trainer.close()
    reads = [(name, caller) for name, caller in calls if name in HOST_READS]
    if optimizer == "sgd":
        assert reads == []
    else:  # scalar AdamW reads its step counter, which torch keeps on the CPU unless capturable/fused
        assert reads and all(name == "item" and "/torch/optim/" in caller for name, caller in reads)
    assert {
        caller.rsplit("/", 3)[-3:] == ["airdream_train", "torch", "feed.py"]
        for name, caller in calls
        if name == "numpy"
    } == {True}  # the reduced host count buffer only


def test_metrics_are_one_interval_late(ctx):
    make = helpers.make_data(0, ctx.accumulation, ctx.microbatch)
    trainer = _trainer(ctx, helpers.probe_training(1), make)
    try:
        trainer.step(0)
        trainer.step(1)
        assert trainer.metrics() == {}
        trainer.step(2)
        late = trainer.metrics()
        trainer.step(3)
        flushed = trainer.metrics(flush=True)
    finally:
        trainer.close()
    assert (late["first_update"], late["update"], late["updates"]) == (0, 1, 2)
    assert late["valid_targets"] == make(0)[1] + make(1)[1]
    assert math.isfinite(late["loss"]) and late["loss_sum"] > 0
    assert (flushed["first_update"], flushed["update"], flushed["updates"]) == (2, 3, 2)
    assert flushed["optimizer_step"] == 4 and flushed["lr"] == helpers.LEARNING_RATE


def test_usage_errors(ctx):
    make = helpers.make_data(0, ctx.accumulation, ctx.microbatch)
    with pytest.raises(ValueError):
        TorchTrainer(ctx, helpers.probe_training(1), [ArrayConsumer(make), ArrayConsumer(make)])
    trainer = _trainer(ctx, helpers.probe_training(1), make)
    try:
        trainer.step(0)
        with pytest.raises(ValueError):
            trainer.step(2)
    finally:
        trainer.close()
    with pytest.raises(RuntimeError):
        trainer.step(1)
    wrong = _trainer(
        ctx, helpers.probe_training(1), helpers.make_data(0, ctx.accumulation, ctx.microbatch + 1)
    )
    try:
        with pytest.raises(ValueError, match="rows"):
            wrong.step(0)
    finally:
        wrong.close()


def test_options():
    assert TorchOptions() == TorchOptions.from_dict({})
    frozen = TorchOptions()
    assert (frozen.reshard_after_forward, frozen.blocking_release, frozen.gradient_as_bucket_view) == (
        False,
        True,
        True,
    )
    assert frozen.bf16(torch.device("cuda")) and not frozen.bf16(torch.device("cpu"))
    assert TorchOptions.from_dict({"input_fields": ["frames"]}).input_fields == ("frames",)
    for bad in ({"unknown": 1}, {"count_lead": 0}, {"precision": "fp16"}):
        with pytest.raises(ValueError):
            TorchOptions.from_dict(bad)
