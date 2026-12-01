from src.data import make_transactions


def test_transactions_are_rare_event_and_valid():
    frame = make_transactions(n=2000, seed=11)
    assert len(frame) == 2000
    assert set(frame["fraud"].unique()).issubset({0, 1})
    assert frame["amount"].gt(0).all()
    assert frame["fraud"].mean() < 0.20
