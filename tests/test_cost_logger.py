from cost_logger import _cost_usd


def test_cost_usd_input_only():
    usage = {"input_tokens": 1_000_000, "output_tokens": 0}
    assert abs(_cost_usd(usage) - 2.00) < 1e-9


def test_cost_usd_output_only():
    usage = {"input_tokens": 0, "output_tokens": 1_000_000}
    assert abs(_cost_usd(usage) - 10.00) < 1e-9


def test_cost_usd_cache_read_is_cheap():
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 1_000_000}
    assert abs(_cost_usd(usage) - 0.20) < 1e-9
