"""Fast smoke tests for generators, model shapes, and guardrails.

Run locally or in Stitch Loop's cloud sandbox:
    pytest -q
"""

from __future__ import annotations

import pytest
from eval.benchmark import MAX_PARAMS, compute_eval_integrity_hash
from eval.tasks import TASK_SPECS, _sudoku6_count_solutions, generate_dataset


def test_generators_deterministic_and_valid() -> None:
    for name, spec in TASK_SPECS.items():
        x1, y1 = generate_dataset(name, count=10, seed=101)
        x2, y2 = generate_dataset(name, count=10, seed=101)
        assert x1 == x2 and y1 == y2
        for x, y in zip(x1, y1):
            assert len(x) == spec.seq_len
            assert len(y) == spec.seq_len
            assert all(0 <= v < spec.vocab_size for v in x)
            assert all(0 <= v < spec.vocab_size for v in y)
        if name == "sudoku6":
            assert _sudoku6_count_solutions(x1[0].copy(), limit=2) == 1


def test_eval_integrity_hash_stable() -> None:
    h1 = compute_eval_integrity_hash()
    h2 = compute_eval_integrity_hash()
    assert len(h1) == 64 and h1 == h2


def test_model_forward_loss_and_predict_smoke() -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    for name, spec in TASK_SPECS.items():
        model = TinyRecursiveModel(
            vocab_size=spec.vocab_size,
            seq_len=spec.seq_len,
        )
        params = sum(p.numel() for p in model.parameters())
        assert params <= MAX_PARAMS, f"{name} exceeded MAX_PARAMS: {params}"

        x = torch.randint(0, spec.vocab_size, (4, spec.seq_len))
        y = torch.randint(0, spec.vocab_size, (4, spec.seq_len))
        loss, meta = model.compute_loss(x, y)
        assert torch.isfinite(loss)
        loss.backward()
        assert "train_exact_batch" in meta

        model.eval()
        preds, exits = model.predict(x, max_steps=3, halt_threshold=0.9)
        assert preds.shape == x.shape
        assert exits.shape == (4,)


def _full_batch_predict_reference(
    model,
    x,
    max_steps: int,
    halt_threshold: float,
    min_steps: int = 1,
):
    import torch

    B = x.size(0)
    final_preds = torch.zeros_like(x)
    exit_steps = torch.full((B,), max_steps, dtype=torch.long, device=x.device)
    if B == 0 or max_steps <= 0:
        return final_preds, exit_steps

    with torch.no_grad():
        x_emb = model.token_emb(x) + model.pos_emb
        h = model.init_state(B, x.device)
        halted = torch.zeros(B, dtype=torch.bool, device=x.device)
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


def test_predict_compaction_halting_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(1234)
    model = TinyRecursiveModel(
        vocab_size=8,
        seq_len=9,
        dim=32,
        depth=1,
        n_latent_steps=2,
        n_sup_steps=2,
    )
    model.eval()

    # 1. Partial halting across multiple steps + verify batch compaction sizes
    x = torch.randint(0, 8, (6, 9))
    x[:, 0] = torch.arange(6)
    with torch.no_grad():
        x_emb_ref = model.token_emb(x) + model.pos_emb
    target_halt_steps = torch.tensor([1, 2, 2, 4, 99, 1], dtype=torch.long)

    orig_forward_step = model.forward_step
    state = {"step": 0, "batch_sizes": []}

    def scheduled_forward_step(x_emb, h):
        state["step"] += 1
        state["batch_sizes"].append(x_emb.size(0))
        h_out, logits, _ = orig_forward_step(x_emb, h)
        # Match each active item back to its original batch index via x_emb[:, 0, :]
        diffs = (x_emb[:, 0, :].unsqueeze(1) - x_emb_ref[:, 0, :].unsqueeze(0)).abs().sum(dim=-1)
        orig_indices = diffs.argmin(dim=-1)
        should_halt = state["step"] >= target_halt_steps[orig_indices]
        halt_logit = torch.where(
            should_halt,
            torch.full((x_emb.size(0),), 10.0, device=x_emb.device),
            torch.full((x_emb.size(0),), -10.0, device=x_emb.device),
        )
        return h_out, logits, halt_logit

    monkeypatch.setattr(model, "forward_step", scheduled_forward_step)

    state["step"] = 0
    state["batch_sizes"] = []
    ref_preds, ref_exits = _full_batch_predict_reference(model, x, max_steps=5, halt_threshold=0.85)
    assert state["batch_sizes"] == [6, 6, 6, 6, 6]

    state["step"] = 0
    state["batch_sizes"] = []
    preds, exits = model.predict(x, max_steps=5, halt_threshold=0.85)
    assert state["batch_sizes"] == [6, 4, 2, 2, 1]
    assert torch.equal(preds, ref_preds)
    assert torch.equal(exits, ref_exits)
    assert exits.tolist() == [1, 2, 2, 4, 5, 1]

    # 1b. Partial halting with min_steps gating (no halting or compaction before min_steps)
    state["step"] = 0
    state["batch_sizes"] = []
    ref_preds, ref_exits = _full_batch_predict_reference(
        model, x, max_steps=5, halt_threshold=0.85, min_steps=3
    )
    assert state["batch_sizes"] == [6, 6, 6, 6, 6]

    state["step"] = 0
    state["batch_sizes"] = []
    preds, exits = model.predict(x, max_steps=5, halt_threshold=0.85, min_steps=3)
    assert state["batch_sizes"] == [6, 6, 6, 2, 1]
    assert torch.equal(preds, ref_preds)
    assert torch.equal(exits, ref_exits)
    assert exits.tolist() == [3, 3, 3, 4, 5, 3]

    # Restore original forward_step for remaining cases
    monkeypatch.undo()

    # Track batch sizes on unmodified forward_step
    seen_sizes: list[int] = []

    def tracking_forward_step(x_emb, h):
        seen_sizes.append(x_emb.size(0))
        return orig_forward_step(x_emb, h)

    monkeypatch.setattr(model, "forward_step", tracking_forward_step)

    # 2. Immediate halting (all halt on step 1)
    seen_sizes.clear()
    ref_preds, ref_exits = _full_batch_predict_reference(model, x, max_steps=4, halt_threshold=0.0)
    seen_sizes.clear()
    preds, exits = model.predict(x, max_steps=4, halt_threshold=0.0)
    assert seen_sizes == [6]
    assert torch.equal(preds, ref_preds)
    assert torch.equal(exits, ref_exits)
    assert exits.tolist() == [1] * 6

    # 3. Never-halting (all run to max_steps)
    seen_sizes.clear()
    ref_preds, ref_exits = _full_batch_predict_reference(model, x, max_steps=4, halt_threshold=1.1)
    seen_sizes.clear()
    preds, exits = model.predict(x, max_steps=4, halt_threshold=1.1)
    assert seen_sizes == [6, 6, 6, 6]
    assert torch.equal(preds, ref_preds)
    assert torch.equal(exits, ref_exits)
    assert exits.tolist() == [4] * 6

    # 4. B=1 (both immediate halt and never-halting)
    x1 = x[:1]
    for thresh, expected_steps in [(0.0, [1]), (1.1, [4])]:
        ref_preds, ref_exits = _full_batch_predict_reference(model, x1, max_steps=4, halt_threshold=thresh)
        seen_sizes.clear()
        preds, exits = model.predict(x1, max_steps=4, halt_threshold=thresh)
        assert torch.equal(preds, ref_preds)
        assert torch.equal(exits, ref_exits)
        assert exits.tolist() == expected_steps
        assert seen_sizes == [1] * expected_steps[0]

    # 5. B=0 (empty batch never invokes forward_step)
    x0 = x[:0]
    seen_sizes.clear()
    preds0, exits0 = model.predict(x0, max_steps=4, halt_threshold=0.85)
    assert seen_sizes == []
    assert preds0.shape == (0, 9)
    assert preds0.dtype == x0.dtype
    assert exits0.shape == (0,)
    assert exits0.dtype == torch.long
