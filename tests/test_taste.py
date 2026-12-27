import numpy as np

from taste import model, rules


def test_polyester_ignores_lining_but_not_blends():
    assert rules.all_polyester("Polyester 100%")
    assert rules.all_polyester("Shell: 100% recycled polyester; Lining: Cotton 100%")
    assert not rules.all_polyester("Shell: Cotton 100%; Lining: Polyester 100%")
    assert not rules.all_polyester("Polyester 95%, Elastane 5%")
    assert not rules.all_polyester("Shell: Polyester 100%; Collar: Wool 100%")
    assert not rules.all_polyester("")


def test_kind_from_listing():
    assert rules.kind_from_listing("shirts-and-blouses") == "top"
    assert rules.kind_from_listing("skirts") == "bottom"
    assert rules.kind_from_listing(None) is None


def people(n=200, d=32, seed=1):
    r = np.random.default_rng(seed)
    x = r.normal(size=(n, d))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x, (x[:, 0] > 0).astype(float)


def test_learns_a_hidden_preference():
    x, y = people()
    s = model.score(x[100:], x[:0], x[:100], y[:100])
    assert s[y[100:] == 1].mean() > s[y[100:] == 0].mean() + 0.2
    assert model.held_out(x, y) > 0.8


def test_random_answers_are_not_called_a_taste():
    x, _ = people(400)
    y = np.random.default_rng(5).integers(0, 2, 400).astype(float)
    assert 0.35 < model.held_out(x, y) < 0.65


def test_works_before_there_is_anything_to_learn_from():
    x, _ = people()
    assert (model.score(x, x[:0], x[:0], []) == 0.5).all()
    assert model.fit(x[:3], [1, 1, 1]) is None
    assert model.score(x, x[:5], x[:0], []).argmax() < 5


def test_walking_past_is_a_no_and_plain_is_never_recommended():
    assert model.CHOICES["pass"] == model.CHOICES["no"] == 0
    assert rules.is_plain("Fitted T-shirt", 0.99)
    assert rules.is_plain("Straight trousers", 0.2)
    assert not rules.is_plain("Sequined midi skirt", 0.9)


def test_occasion_splits_what_they_love():
    x, y = people()
    s = model.occasion(x[100:], x[:100], ["home"] * 100, y[:100] == 1, "fancy")
    assert s[y[100:] == 1].mean() > s[y[100:] == 0].mean() + 0.2
    assert (model.occasion(x, x[:0], [], [], "fancy") == 0.5).all()


def test_winter_pins_do_not_push_summer_clothes_down():
    x, _ = people()
    seasons = ["cold"] * 100 + ["warm"] * 100
    guess = model.pin_guess(x, x[:20], seasons)
    assert abs(guess[:100].mean() - guess[100:].mean()) < 0.01
    assert model.pin_guess(x, x[:20])[:100].mean() > model.pin_guess(x, x[:20])[100:].mean()
