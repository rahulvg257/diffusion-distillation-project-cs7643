"""Trainer resume: shuffle order with workers, experiment compatibility, provenance."""

import copy
import json
import re

import numpy as np
import pytest
import torch
import zarr

from diff_dist.checkpoint import load_checkpoint, policy_from_checkpoint
from diff_dist.config import Config, UNetConfig
from diff_dist.train import SELECTION_METRIC, Trainer

IMAGE_SIZE = 96
EPISODE_LENGTHS = [20, 18, 15]
TINY_WIDTHS = (8, 16, 32)
ORDER_TEST_WORKERS = 2


def write_synthetic_store(path, rng: np.random.Generator) -> None:
    n = sum(EPISODE_LENGTHS)
    root = zarr.open_group(str(path), mode="w")
    img = rng.integers(0, 256, size=(n, IMAGE_SIZE, IMAGE_SIZE, 3)).astype(np.uint8)
    root.create_array("data/img", data=img)
    root.create_array("data/state", data=rng.uniform(0, 512, (n, 5)).astype(np.float32))
    root.create_array(
        "data/action", data=rng.uniform(0, 512, (n, 2)).astype(np.float32)
    )
    root.create_array(
        "meta/episode_ends", data=np.cumsum(EPISODE_LENGTHS).astype(np.int64)
    )


@pytest.fixture
def synthetic_config(tmp_path) -> Config:
    """Two training episodes (~24 windows), tiny model, full epochs of 6 batches."""
    store = tmp_path / "store.zarr"
    write_synthetic_store(store, np.random.default_rng(0))
    cfg = Config()
    cfg.data.zarr_path = str(store)
    cfg.data.val_fraction = 0.34  # one of three episodes held out
    cfg.data.num_workers = 0
    cfg.data.pin_memory = False
    cfg.unet = UNetConfig(down_dims=TINY_WIDTHS)
    cfg.train.device = "cpu"
    cfg.train.epochs = 2
    cfg.train.validate_every_epochs = 2
    cfg.train.batch_size = 4
    cfg.train.output_dir = str(tmp_path / "run")
    cfg.optim.warmup_steps = 1
    return cfg


def batch_order(trainer: Trainer) -> list[list[float]]:
    """Identify every batch of one loader pass by its first normalized action."""
    return [batch["action"][:, 0, 0].tolist() for batch in trainer.loader]


def run_one_epoch(trainer: Trainer) -> None:
    trainer.epoch += 1
    trainer.train_epoch()


def test_resumed_epoch_order_matches_uninterrupted_run_with_workers(synthetic_config):
    synthetic_config.data.num_workers = ORDER_TEST_WORKERS
    first = Trainer(synthetic_config)
    run_one_epoch(first)
    checkpoint = first.save()
    # Saving touches no rng stream, so this is the uninterrupted epoch-2 order.
    expected_epoch2 = batch_order(first)
    assert len(expected_epoch2) == len(first.loader) > 1

    resumed = Trainer(synthetic_config)
    resumed.resume(checkpoint)
    assert resumed.epoch == 1 and resumed.global_step == first.global_step
    assert batch_order(resumed) == expected_epoch2


def test_resume_rejects_changed_experiment_config(synthetic_config):
    trainer = Trainer(synthetic_config)
    run_one_epoch(trainer)
    checkpoint = trainer.save()
    changed = Trainer(copy.deepcopy(synthetic_config))
    changed.cfg.edm.sigma_data = 0.75
    with pytest.raises(ValueError, match=r"config\.edm\.sigma_data"):
        changed.resume(checkpoint)
    longer = Trainer(copy.deepcopy(synthetic_config))
    longer.cfg.train.epochs = 4
    with pytest.raises(ValueError, match=r"config\.train\.epochs"):
        longer.resume(checkpoint)


def test_resume_rejects_different_dataset_hash(synthetic_config):
    trainer = Trainer(synthetic_config)
    run_one_epoch(trainer)
    checkpoint = trainer.save()
    other = Trainer(copy.deepcopy(synthetic_config))
    other.manifest = {**other.manifest, "dataset_sha256": "changed"}
    with pytest.raises(ValueError, match=r"manifest\.dataset_sha256"):
        other.resume(checkpoint)


def test_resume_accepts_operational_changes_and_records_provenance(synthetic_config):
    trainer = Trainer(synthetic_config)
    run_one_epoch(trainer)
    checkpoint = trainer.save()
    saved = load_checkpoint(checkpoint)
    assert saved["original_manifest"] == trainer.manifest
    assert saved["parent_checkpoint"] is None

    operational = copy.deepcopy(synthetic_config)
    operational.data.num_workers = 1
    operational.train.log_every_steps = 7
    operational.train.device = "cpu"
    resumed = Trainer(operational)
    resumed.resume(checkpoint)
    run_one_epoch(resumed)
    payload = load_checkpoint(resumed.save())
    assert payload["parent_checkpoint"] == str(checkpoint)
    assert payload["original_manifest"] == trainer.manifest
    assert payload["manifest"] == resumed.manifest
    assert payload["epoch"] == 2
    assert set(payload["rng_states"]) >= {"torch_cpu", "shuffle", "worker", "device"}


BEST_SCORE = 0.8
WORSE_SCORE = 0.5


def injected_summary(score: float) -> dict:
    return {SELECTION_METRIC: score}


def select_epoch_as_best(trainer: Trainer, score: float):
    """Run one epoch, record ``score`` as its validation result, save and mark best."""
    run_one_epoch(trainer)
    assert trainer.record_selection(injected_summary(score))
    path = trainer.save()
    trainer.mark_best(path)
    return path


def test_resume_into_new_output_dir_carries_best_checkpoint(
    synthetic_config, tmp_path, monkeypatch
):
    synthetic_config.train.validate_every_epochs = 1
    first = Trainer(synthetic_config)
    checkpoint = select_epoch_as_best(first, BEST_SCORE)

    moved = copy.deepcopy(synthetic_config)
    moved.train.output_dir = str(tmp_path / "moved")
    resumed = Trainer(moved)
    resumed.resume(checkpoint)
    monkeypatch.setattr(resumed, "validate", lambda: injected_summary(WORSE_SCORE))
    resumed.fit()

    assert resumed.best_epoch == 1 and resumed.epoch == 2
    carried = tmp_path / "moved" / "checkpoints" / "epoch_0001.pt"
    convenience = tmp_path / "moved" / "checkpoints" / "best.pt"
    assert carried.is_file() and convenience.is_file()
    assert load_checkpoint(carried)["epoch"] == 1
    assert load_checkpoint(convenience)["epoch"] == 1
    assert resumed.best_checkpoint_path == str(carried)
    selection = json.loads((tmp_path / "moved" / "selection.json").read_text())
    assert selection["best_epoch"] == 1 and selection["best_value"] == BEST_SCORE
    assert selection["checkpoint"] == str(carried)
    epoch2 = load_checkpoint(tmp_path / "moved" / "checkpoints" / "epoch_0002.pt")
    assert epoch2["best_epoch"] == 1
    assert epoch2["best_checkpoint_path"] == str(carried)
    assert epoch2["selection"] == selection


MARKER_PARAM = "encoder.projection.bias"


def stamp_marker(trainer: Trainer, value: float) -> None:
    """Fill one parameter of the raw and EMA nets so weights identify their epoch."""
    with torch.no_grad():
        for net in (trainer.net, trainer.ema_net):
            dict(net.named_parameters())[MARKER_PARAM].fill_(value)


LATER_WINNER_SCORE = 0.9


def continue_in_b_with_later_winner(synthetic_config, tmp_path):
    """A selects epoch 1 / BEST_SCORE (marker 1.0); B inherits it, saves a worse
    epoch 2 (marker 2.0), then selects epoch 3 / LATER_WINNER_SCORE (marker 3.0).

    Returns B's config and its epoch-2 checkpoint, whose recorded best is epoch 1.
    """
    synthetic_config.train.epochs = 4
    synthetic_config.train.validate_every_epochs = 1
    run_a = Trainer(synthetic_config)
    run_one_epoch(run_a)
    stamp_marker(run_a, 1.0)
    assert run_a.record_selection(injected_summary(BEST_SCORE))
    a1 = run_a.save()
    run_a.mark_best(a1)

    cfg_b = copy.deepcopy(synthetic_config)
    cfg_b.train.output_dir = str(tmp_path / "B")
    run_b = Trainer(cfg_b)
    run_b.resume(a1)
    run_one_epoch(run_b)
    stamp_marker(run_b, 2.0)
    assert not run_b.record_selection(injected_summary(WORSE_SCORE))
    b2 = run_b.save()
    run_one_epoch(run_b)
    stamp_marker(run_b, 3.0)
    assert run_b.record_selection(injected_summary(LATER_WINNER_SCORE))
    run_b.mark_best(run_b.save())
    assert load_checkpoint(tmp_path / "B" / "checkpoints" / "best.pt")["epoch"] == 3
    return cfg_b, b2


def test_inherited_best_reference_survives_later_winner(synthetic_config, tmp_path):
    _, b2 = continue_in_b_with_later_winner(synthetic_config, tmp_path)

    cfg_c = copy.deepcopy(synthetic_config)
    cfg_c.train.output_dir = str(tmp_path / "C")
    run_c = Trainer(cfg_c)
    run_c.resume(b2)
    assert run_c.best_epoch == 1 and run_c.best_selection == BEST_SCORE
    carried = tmp_path / "C" / "checkpoints" / "epoch_0001.pt"
    assert carried.is_file()
    assert run_c.best_checkpoint_path == str(carried)
    payload = load_checkpoint(carried)
    assert payload["epoch"] == 1
    assert torch.all(payload["ema_model"][MARKER_PARAM] == 1.0)
    assert torch.all(payload["model"][MARKER_PARAM] == 1.0)
    assert load_checkpoint(tmp_path / "C" / "checkpoints" / "best.pt")["epoch"] == 1
    selection = json.loads((tmp_path / "C" / "selection.json").read_text())
    assert selection["best_epoch"] == 1 and selection["best_value"] == BEST_SCORE
    assert selection["checkpoint"] == str(carried)


def test_same_dir_resume_of_earlier_checkpoint_refreshes_best_outputs(
    synthetic_config, tmp_path, monkeypatch
):
    cfg_b, b2 = continue_in_b_with_later_winner(synthetic_config, tmp_path)
    immutable = tmp_path / "B" / "checkpoints" / "epoch_0001.pt"
    best_file = tmp_path / "B" / "checkpoints" / "best.pt"
    selection_file = tmp_path / "B" / "selection.json"
    assert json.loads(selection_file.read_text())["best_epoch"] == 3

    resumed = Trainer(copy.deepcopy(cfg_b))
    resumed.resume(b2)
    assert resumed.best_epoch == 1 and resumed.best_selection == BEST_SCORE
    assert resumed.best_checkpoint_path == str(immutable)
    assert load_checkpoint(best_file)["epoch"] == 1
    assert json.loads(selection_file.read_text())["best_epoch"] == 1

    monkeypatch.setattr(resumed, "validate", lambda: injected_summary(WORSE_SCORE))
    resumed.fit()

    assert resumed.epoch == 4
    assert resumed.best_epoch == 1 and resumed.best_selection == BEST_SCORE
    assert resumed.best_checkpoint_path == str(immutable)
    selection = json.loads(selection_file.read_text())
    assert selection["best_epoch"] == 1 and selection["best_value"] == BEST_SCORE
    assert selection["checkpoint"] == str(immutable)
    newest = load_checkpoint(tmp_path / "B" / "checkpoints" / "epoch_0004.pt")
    assert newest["best_epoch"] == 1 and newest["best_selection"] == BEST_SCORE
    assert newest["best_checkpoint_path"] == str(immutable)
    assert newest["selection"] == selection
    best = load_checkpoint(best_file)
    assert best["epoch"] == 1
    assert best["selection"]["best_epoch"] == 1
    assert best["selection"]["best_value"] == BEST_SCORE
    assert torch.all(best["model"][MARKER_PARAM] == 1.0)
    assert torch.all(best["ema_model"][MARKER_PARAM] == 1.0)


@pytest.mark.parametrize("tamper", ["epoch", "best_value"])
def test_resume_raises_when_best_artifact_disagrees_with_record(
    synthetic_config, tamper
):
    synthetic_config.train.validate_every_epochs = 1
    trainer = Trainer(synthetic_config)
    best_path = select_epoch_as_best(trainer, BEST_SCORE)
    run_one_epoch(trainer)
    assert not trainer.record_selection(injected_summary(WORSE_SCORE))
    later = trainer.save()
    payload = load_checkpoint(best_path)
    if tamper == "epoch":
        payload["epoch"] = 7
    else:
        payload["selection"] = {**payload["selection"], "best_value": 0.1}
    torch.save(payload, best_path)
    other = Trainer(copy.deepcopy(synthetic_config))
    with pytest.raises(ValueError, match="does not match the selection record"):
        other.resume(later)


def test_resume_raises_when_recorded_best_checkpoint_is_missing(synthetic_config):
    synthetic_config.train.validate_every_epochs = 1
    trainer = Trainer(synthetic_config)
    best_path = select_epoch_as_best(trainer, BEST_SCORE)
    run_one_epoch(trainer)
    assert not trainer.record_selection(injected_summary(WORSE_SCORE))
    later = trainer.save()
    best_path.unlink()
    other = Trainer(copy.deepcopy(synthetic_config))
    with pytest.raises(ValueError, match=re.escape(str(best_path))):
        other.resume(later)


def test_mark_best_refuses_epoch_other_than_recorded_best(synthetic_config):
    trainer = Trainer(synthetic_config)
    path = select_epoch_as_best(trainer, BEST_SCORE)
    trainer.epoch = 2
    with pytest.raises(ValueError, match="recorded best is epoch 1"):
        trainer.mark_best(path)


ACCELERATOR_SEED_FUNCTIONS = (
    (torch.cuda, "manual_seed_all"),
    (torch.mps, "manual_seed"),
    (torch.xpu, "manual_seed_all"),
    (torch.mtia, "manual_seed_all"),
    (torch.random, "_seed_custom_device"),
)


def test_model_construction_seeds_only_the_cpu_generator(synthetic_config, monkeypatch):
    calls: list[tuple[str, int]] = []
    for module, name in ACCELERATOR_SEED_FUNCTIONS:
        monkeypatch.setattr(
            module, name, lambda seed, _name=name: calls.append((_name, seed))
        )
    torch.default_generator.manual_seed(1234)
    before = torch.get_rng_state()
    trainer = Trainer(synthetic_config)
    assert calls == []
    assert torch.equal(torch.get_rng_state(), before)

    run_one_epoch(trainer)
    payload = load_checkpoint(trainer.save())
    before = torch.get_rng_state()
    policy_from_checkpoint(payload, "cpu")
    assert calls == []
    assert torch.equal(torch.get_rng_state(), before)
