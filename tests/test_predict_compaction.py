"""Unit tests for active-batch compaction, lazy head evaluation, and halting calibration."""

from __future__ import annotations

import pytest
from eval.tasks import TASK_SPECS, TaskSpec


@pytest.fixture()
def torch_mod():
    return pytest.importorskip("torch")


def _reference_uncompacted_predict(
    model,
    x,
    max_steps: int,
    halt_threshold: float,
    min_steps: int,
):
    """Uncompacted full-batch reference implementation of TinyRecursiveModel.predict."""
    import torch

    with torch.no_grad():
        x_emb = model.token_emb(x) + model._pos_emb()
        B = x.size(0)
        h = model.init_state(B, x.device)

        final_preds = torch.zeros_like(x)
        halted = torch.zeros(B, dtype=torch.bool, device=x.device)
        exit_steps = torch.full((B,), max_steps, dtype=torch.long, device=x.device)
        preds = final_preds

        for step in range(1, max_steps + 1):
            h, logits, halt_logit = model.forward_step(x_emb, h)
            preds = logits.argmax(dim=-1)
            halt_prob = torch.sigmoid(halt_logit)

            if step >= min_steps:
                newly_halted = (~halted) & (halt_prob >= halt_threshold)
                if newly_halted.any():
                    final_preds[newly_halted] = preds[newly_halted]
                    exit_steps[newly_halted] = step
                    halted = halted | newly_halted

                if halted.all():
                    break

        if (~halted).any():
            final_preds[~halted] = preds[~halted]

        return final_preds, exit_steps


@pytest.mark.parametrize(
    "batch_size,min_steps,max_steps,halt_threshold",
    [
        (1, 1, 6, 0.5),
        (8, 1, 8, 0.5),
        (16, 2, 8, 0.48),
        (16, 4, 8, 0.52),
        (12, 4, 4, 0.5),
        (10, 6, 8, 0.99),
    ],
)
def test_compacted_predict_matches_uncompacted_reference(
    torch_mod,
    batch_size: int,
    min_steps: int,
    max_steps: int,
    halt_threshold: float,
) -> None:
    from src.model import TinyRecursiveModel

    torch_mod.manual_seed(1234)
    model = TinyRecursiveModel(vocab_size=7, seq_len=36, dim=32, depth=2, box_shape=(2, 3))
    # Bias halt_head weights slightly so different items halt at different steps
    with torch_mod.no_grad():
        model.halt_head.weight.mul_(5.0)
    model.eval()

    x = torch_mod.randint(0, 7, (batch_size, 36))
    ref_preds, ref_exits = _reference_uncompacted_predict(
        model, x, max_steps=max_steps, halt_threshold=halt_threshold, min_steps=min_steps
    )
    preds, exits = model.predict(
        x, max_steps=max_steps, halt_threshold=halt_threshold, min_steps=min_steps
    )

    assert torch_mod.equal(preds, ref_preds)
    assert torch_mod.equal(exits, ref_exits)


def test_heads_skipped_before_min_steps_and_batch_compacts(torch_mod) -> None:
    from src.model import TinyRecursiveModel

    torch_mod.manual_seed(7)
    model = TinyRecursiveModel(vocab_size=10, seq_len=36, dim=32, depth=2)
    model.eval()

    # Construct a controlled halt schedule: items halt on steps 3, 4, 5, and never (max_steps=6)
    schedule_step = {"step": 0}
    target_exit = [3, 6, 4, 3, 5, 6]
    orig_strm_step = model.strm_step
    orig_halt_head = model.halt_head
    orig_out_head = model.out_head

    strm_batch_sizes: list[int] = []
    halt_call_steps: list[int] = []
    out_call_steps: list[int] = []
    out_call_batch_sizes: list[int] = []

    active_tracker = list(range(len(target_exit)))

    def wrapped_strm_step(x_emb, h):
        schedule_step["step"] += 1
        strm_batch_sizes.append(int(x_emb.size(0)))
        return orig_strm_step(x_emb, h)

    class _ScheduledHaltHead(torch_mod.nn.Module):
        def forward(self, pooled):
            step = schedule_step["step"]
            halt_call_steps.append(step)
            logits = []
            next_active = []
            for orig_i in active_tracker:
                if target_exit[orig_i] == step:
                    logits.append(10.0)
                else:
                    logits.append(-10.0)
                    next_active.append(orig_i)
            active_tracker[:] = next_active
            return torch_mod.tensor(logits, dtype=pooled.dtype, device=pooled.device).unsqueeze(-1)

    def _record_out_head(_mod, inp, _out):
        out_call_steps.append(schedule_step["step"])
        out_call_batch_sizes.append(int(inp[0].size(0)))

    model.strm_step = wrapped_strm_step  # type: ignore[method-assign]
    model.halt_head = _ScheduledHaltHead()
    hook = model.out_head.register_forward_hook(_record_out_head)

    x = torch_mod.randint(0, 10, (len(target_exit), 36))
    try:
        preds, exits = model.predict(x, max_steps=6, halt_threshold=0.85, min_steps=3)
    finally:
        hook.remove()
        model.strm_step = orig_strm_step  # type: ignore[method-assign]
        model.halt_head = orig_halt_head

    assert preds.shape == x.shape
    assert exits.tolist() == target_exit
    # Zero head calls for steps 1..min_steps-1
    assert all(s >= 3 for s in halt_call_steps)
    assert all(s >= 3 for s in out_call_steps)
    # Batch size shrinks as items halt: 6 -> 6 -> 6 -> 4 -> 3 -> 2
    assert strm_batch_sizes == [6, 6, 6, 4, 3, 2]
    # out_head called only for newly halted items (2 at step 3, 1 at step 4, 1 at step 5) + 2 at step 6
    assert out_call_steps == [3, 4, 5, 6]
    assert out_call_batch_sizes == [2, 1, 1, 2]

    # Verify each scattered prediction matches running that single item for its exact exit step
    for i, exit_step in enumerate(target_exit):
        single_pred, single_exit = model.predict(
            x[i : i + 1], max_steps=exit_step, halt_threshold=0.99, min_steps=exit_step
        )
        assert single_exit.item() == exit_step
        assert torch_mod.equal(preds[i], single_pred[0])


def test_edge_case_min_steps_equals_max_steps(torch_mod) -> None:
    from src.model import TinyRecursiveModel

    torch_mod.manual_seed(11)
    model = TinyRecursiveModel(vocab_size=5, seq_len=81, dim=32, depth=2)
    model.eval()

    halt_calls = 0
    out_calls = 0

    def count_halt(_m, _inp, _out):
        nonlocal halt_calls
        halt_calls += 1

    def count_out(_m, _inp, _out):
        nonlocal out_calls
        out_calls += 1

    h1 = model.halt_head.register_forward_hook(count_halt)
    h2 = model.out_head.register_forward_hook(count_out)
    try:
        x = torch_mod.randint(0, 5, (5, 81))
        preds, exits = model.predict(x, max_steps=4, halt_threshold=0.5, min_steps=4)
    finally:
        h1.remove()
        h2.remove()

    assert preds.shape == x.shape
    assert exits.tolist() == [4, 4, 4, 4, 4]
    assert halt_calls == 0
    assert out_calls == 1


def test_edge_case_all_items_halt_at_min_steps(torch_mod) -> None:
    from src.model import TinyRecursiveModel

    torch_mod.manual_seed(13)
    model = TinyRecursiveModel(vocab_size=7, seq_len=36, dim=32, depth=2)
    with torch_mod.no_grad():
        model.halt_head.weight.zero_()
        model.halt_head.bias.fill_(10.0)
    model.eval()

    strm_calls = 0
    orig_strm_step = model.strm_step

    def counting_strm_step(x_emb, h):
        nonlocal strm_calls
        strm_calls += 1
        return orig_strm_step(x_emb, h)

    model.strm_step = counting_strm_step  # type: ignore[method-assign]

    x = torch_mod.randint(0, 7, (6, 36))
    preds, exits = model.predict(x, max_steps=8, halt_threshold=0.85, min_steps=2)

    assert preds.shape == x.shape
    assert exits.tolist() == [2] * 6
    assert strm_calls == 2


def test_edge_case_no_items_halt_before_max_steps(torch_mod) -> None:
    from src.model import TinyRecursiveModel

    torch_mod.manual_seed(17)
    model = TinyRecursiveModel(vocab_size=7, seq_len=36, dim=32, depth=2)
    with torch_mod.no_grad():
        model.halt_head.weight.zero_()
        model.halt_head.bias.fill_(-10.0)
    model.eval()

    out_calls = 0
    halt_calls = 0

    def count_out(_m, _inp, _out):
        nonlocal out_calls
        out_calls += 1

    def count_halt(_m, _inp, _out):
        nonlocal halt_calls
        halt_calls += 1

    h1 = model.out_head.register_forward_hook(count_out)
    h2 = model.halt_head.register_forward_hook(count_halt)
    try:
        x = torch_mod.randint(0, 7, (6, 36))
        preds, exits = model.predict(x, max_steps=6, halt_threshold=0.9, min_steps=3)
    finally:
        h1.remove()
        h2.remove()

    assert preds.shape == x.shape
    assert exits.tolist() == [6] * 6
    # halt_head runs only on steps 3, 4, 5 (skipped on 1, 2 and on final step 6)
    assert halt_calls == 3
    # out_head runs once at the end for all remaining items
    assert out_calls == 1


def test_predict_batch_task_aware_config_and_meta(torch_mod) -> None:
    from src.infer import DEFAULT_HALT_CONFIG, TASK_HALT_CONFIG, predict_batch
    from src.model import TinyRecursiveModel

    for name, spec in TASK_SPECS.items():
        model = TinyRecursiveModel(vocab_size=spec.vocab_size, seq_len=spec.seq_len, dim=32, depth=2)
        model.eval()
        x = torch_mod.randint(0, spec.vocab_size, (5, spec.seq_len))
        preds, meta = predict_batch(model, x, spec=spec)
        expected_min, expected_max, expected_thr = TASK_HALT_CONFIG[name]
        assert preds.shape == x.shape
        assert meta["min_steps"] == expected_min
        assert meta["max_steps"] == expected_max
        assert meta["halt_threshold"] == expected_thr
        assert expected_min <= meta["mean_exit_steps"] <= expected_max

    # Fallback default for an unknown task spec
    custom_spec = TaskSpec(
        name="custom_grid",
        grid_h=6,
        grid_w=6,
        vocab_size=7,
        num_dev_eval=10,
        num_holdout_eval=10,
        train_budget_sec=10.0,
    )
    model = TinyRecursiveModel(vocab_size=7, seq_len=36, dim=32, depth=2)
    model.eval()
    x = torch_mod.randint(0, 7, (4, 36))
    preds, meta = predict_batch(model, x, spec=custom_spec)
    assert preds.shape == x.shape
    assert (meta["min_steps"], meta["max_steps"], meta["halt_threshold"]) == DEFAULT_HALT_CONFIG
