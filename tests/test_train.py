import json
import re

import pytest

from slm_intent_lora import train


@pytest.mark.parametrize(
    ("name", "trained"),
    [
        ("model.language_model.layers.0.self_attn.q_proj", True),
        ("model.language_model.layers.34.mlp.down_proj", True),
        ("model.language_model.per_layer_model_projection", False),
        ("model.language_model.layers.3.per_layer_projection", False),
        ("model.audio_tower.layers.0.self_attn.q_proj", False),
        ("model.vision_tower.encoder.layers.0.mlp.down_proj", False),
        ("lm_head", False),
    ],
)
def test_lora_targets_language_model_projections_only(name, trained):
    # PEFT matches a string target_modules with re.fullmatch on the module name.
    assert bool(re.fullmatch(train.TARGETS, name)) is trained


def test_arguments_match_the_protocol(tmp_path):
    args = train.arguments(seed=1, run_dir=tmp_path, max_steps=-1)
    assert (args.per_device_train_batch_size, args.gradient_accumulation_steps) == (16, 1)
    assert (args.num_train_epochs, args.learning_rate, args.weight_decay) == (3, 2e-4, 0.01)
    assert args.get_warmup_steps(1689) == 51  # 3% of all steps, rounded up
    assert (args.seed, args.data_seed, args.save_strategy) == (1, 1, "epoch")
    assert not args.fp16 and not args.bf16


def test_keep_copies_each_epoch_adapter_in_step_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run_dir = tmp_path / "runs" / "seed0"
    for step in (1126, 563, 1689):  # created out of order; a string sort would put 1126 first
        checkpoint = run_dir / f"checkpoint-{step}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "adapter_model.safetensors").write_text(str(step))
        (checkpoint / "adapter_config.json").write_text("{}")
    out = train.keep(0, run_dir, [{"loss": 1.0, "step": 25}])
    assert [(out / f"epoch{e}" / "adapter_model.safetensors").read_text() for e in (1, 2, 3)] == [
        "563",
        "1126",
        "1689",
    ]
    log = json.loads((tmp_path / "results/train/seed0_log_history.json").read_text())
    assert log == [{"loss": 1.0, "step": 25}]


def test_keep_refuses_a_run_without_three_checkpoints(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs/seed0/checkpoint-563").mkdir(parents=True)
    with pytest.raises(AssertionError):
        train.keep(0, tmp_path / "runs/seed0", [])
