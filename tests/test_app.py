from streamlit.testing.v1 import AppTest

from gesture_atlas.model import ROOT


def test_replay_filter_and_jump():
    app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
    assert not app.exception
    app.selectbox[0].select("peace").run()
    buttons = [b for b in app.button if "Peace sign" in b.label]
    assert len(buttons) == 2
    buttons[-1].click().run()
    assert app.slider[0].value > 0
    assert not app.exception
