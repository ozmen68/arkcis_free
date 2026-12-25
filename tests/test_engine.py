"""Ekran kartı motoru: kart yerine geçen sahte oturumlarla geri dönüş kuralları."""
import numpy as np
import pytest
from test_automation import idle, until, win  # noqa: F401

from pafta import deepui, engine

X = {"x": np.random.default_rng(0).normal(0, 1, (1, 3, 512, 512)).astype("float32")}


class Card:
    def __init__(self, real, change):
        self.real, self.change, self.count = real, change, 0

    def get_providers(self):
        return ["DmlExecutionProvider", "CPUExecutionProvider"]

    def run(self, names, feed):
        self.count += 1
        return self.change([v.copy() for v in self.real.run(names, feed)], self.count)


def _fail(v, n):
    raise RuntimeError("aygıt kayboldu")


def _late(v, n):
    return v if n < 3 else _fail(v, n)


@pytest.fixture
def card(monkeypatch):
    real, made = engine._session, []

    def use(change):
        def session(model, provider):
            if provider == "CPUExecutionProvider":
                return real(model, provider)
            made.append(Card(real(model, "CPUExecutionProvider"), change))
            return made[-1]
        monkeypatch.setattr(engine, "_session", session)
        monkeypatch.setattr(engine, "available", lambda: "DmlExecutionProvider")
        monkeypatch.setattr(engine, "wanted", True)
        return made
    return use


@pytest.mark.parametrize("change, kept, runs", [(lambda v, n: [a * 1.0005 for a in v], True, 4), (lambda v, n: [a * 1.5 for a in v], False, 1),
                                                (lambda v, n: [a * np.nan for a in v], False, 1), (_fail, False, 1), (_late, False, 3)])
def test_card_is_checked_and_dropped_when_wrong(card, change, kept, runs):
    made, model = card(change), engine._probe()
    right = engine._session(model, "CPUExecutionProvider").run(None, X)[0]
    net = engine.Net(model)
    for _ in range(4):
        assert np.allclose(net.run(None, X)[0], right, rtol=1e-3, atol=1e-4)
    assert (net.fast is not None) == kept and made[0].count == runs and engine.note.startswith("ekran kartı" if kept else "işlemci")


def test_card_can_be_switched_off(card, monkeypatch):
    made = card(lambda v, n: v)
    monkeypatch.setattr(engine, "wanted", False)
    assert engine.Net(engine._probe()).fast is None and not made


def test_dialog_measures_and_saves(win, card):  # noqa: F811
    card(lambda v, n: v)
    d = deepui.CardDialog(win)
    d.measure()
    idle(win)
    assert "Ekran kartı çalışıyor" in d.result.text() and d.go.isEnabled()
    d.on.setChecked(False)
    assert win.settings.value("ekran_karti") == "0" and engine.wanted is False
    d.on.setChecked(True)
