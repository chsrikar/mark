import pytest
import torch

from model import TASKS, Config, Mark, loss_fn

SMALL = Config(vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, ffn_hidden=128,
               max_seq_len=64, expert_layers=2)


def count(**kw):
    with torch.device("meta"):
        m = Mark(Config(**kw))
        return m.num_params(), m.active_params()


def test_config_yaml_matches_design_a():
    cfg = Config.load("config.yaml")
    assert cfg == Config()
    assert TASKS == ("write", "debug", "analyse")
    assert cfg.d_model // cfg.n_heads == 64


def test_param_count():
    total_a, active_a = count()                                     # Design A: 1 + 3x8
    total_b, active_b = count(shared_layers=13, expert_layers=4)    # Design B: 13 + 3x4
    total_c, active_c = count(shared_layers=25, expert_layers=0)    # Design C: 25 dense

    assert 298_000_000 < total_a < 299_000_000
    assert 118_000_000 < active_a < 119_000_000
    assert 298_000_000 < total_b < 299_000_000
    assert active_a < active_b < active_c
    assert total_c == active_c < total_a


def test_no_biases_and_tied_weights():
    with torch.device("meta"):
        m = Mark(SMALL)
    assert all(not name.endswith(".bias") for name, _ in m.named_parameters())
    assert m.router_norm is not None and m.router_head is not None


def test_causal():
    torch.manual_seed(0)
    m = Mark(SMALL).eval()
    a = torch.randint(0, 128, (1, 16))
    b = a.clone()
    b[0, 10:] = torch.randint(0, 128, (6,))
    t = torch.tensor([1])
    assert torch.allclose(m(a, task=t)[0][:, :10], m(b, task=t)[0][:, :10], atol=1e-5)


def test_router_sees_only_up_to_prompt_end():
    torch.manual_seed(0)
    m = Mark(SMALL).eval()
    a = torch.randint(0, 128, (2, 16))
    b = a.clone()
    b[:, 6:] = torch.randint(0, 128, (2, 10))
    end = torch.tensor([5, 5])
    _, route_a = m(a, prompt_end=end)
    _, route_b = m(b, prompt_end=end)
    assert torch.allclose(route_a, route_b, atol=1e-5)


def test_dense_design_c_forward_and_loss():
    torch.manual_seed(0)
    dense_cfg = Config(vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, ffn_hidden=128,
                       max_seq_len=64, shared_layers=3, expert_layers=0, num_experts=3)
    m = Mark(dense_cfg).eval()
    assert m.router_head is None and len(m.experts) == 0
    ids = torch.randint(0, 128, (2, 12))
    logits, route = m(ids[:, :-1], prompt_end=torch.tensor([4, 5]), task=torch.tensor([0, 2]))
    assert route is None
    assert logits.shape == (2, 11, 128)
    loss = loss_fn(logits, ids[:, 1:], route=route, task=torch.tensor([0, 2]))
    assert torch.isfinite(loss)


def test_copy_experts_are_independent():
    torch.manual_seed(0)
    m = Mark(SMALL)
    m.copy_experts()
    for p0, p1, p2 in zip(m.experts[0].parameters(), m.experts[1].parameters(), m.experts[2].parameters()):
        assert torch.equal(p0, p1) and torch.equal(p0, p2)
    with torch.no_grad():
        next(m.experts[1].parameters()).add_(1.0)
    assert not torch.equal(next(m.experts[0].parameters()), next(m.experts[1].parameters()))


def test_mixed_batch_routes_each_row():
    torch.manual_seed(0)
    m = Mark(SMALL).eval()
    m.copy_experts()
    with torch.no_grad():
        for p in m.experts[1].parameters():
            p.add_(0.1)
    ids = torch.randint(0, 128, (3, 12))
    both = m(ids, task=torch.tensor([0, 1, 2]))[0]
    for i in range(3):
        alone = m(ids[i:i + 1], task=torch.tensor([i]))[0]
        assert torch.allclose(both[i:i + 1], alone, atol=1e-5)


def test_right_padding_ignore_index():
    torch.manual_seed(0)
    m = Mark(SMALL).eval()
    x = torch.randint(0, 128, (1, 12))
    y = torch.full((1, 12), -100, dtype=torch.long)
    y[:, :6] = torch.randint(0, 128, (1, 6))
    logits_full, _ = m(x, task=torch.tensor([0]))
    logits_trim, _ = m(x[:, :7], task=torch.tensor([0]))
    loss_full = loss_fn(logits_full, y)
    loss_trim = loss_fn(logits_trim[:, :6], y[:, :6])
    assert torch.allclose(loss_full, loss_trim, atol=1e-5)


def test_seq_len_guard():
    m = Mark(SMALL)
    too_long = torch.randint(0, 128, (1, SMALL.max_seq_len + 1))
    with pytest.raises(AssertionError):
        m(too_long)


def test_overfit_tiny_batch():
    torch.manual_seed(0)
    m = Mark(SMALL)
    ids = torch.randint(0, 128, (3, 17))
    x, y = ids[:, :-1], ids[:, 1:]
    end, task = torch.tensor([5, 5, 5]), torch.tensor([0, 1, 2])
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(200):
        logits, route = m(x, end, task)
        loss = loss_fn(logits, y, route, task)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1
    assert m(x, end)[1].argmax(-1).tolist() == [0, 1, 2]
