from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_interface_topic_switch_and_oov_guard():
    a=AppTest.from_file(Path(__file__).resolve().parents[1]/'app.py',default_timeout=30).run()
    assert not a.exception and len(a.dataframe)==3
    a.selectbox[0].set_value(4)
    a.text_area[0].set_value('quasar nebula galaxy').run()
    assert not a.exception and len(a.dataframe)==2
    assert a.metric[0].value=='0%'
    assert any('No known terms' in w.value for w in a.warning)
    a.text_area[0].set_value('guitar melody piano rhythm').run()
    assert not a.exception and len(a.dataframe)==3
    assert abs(a.dataframe[2].value.mixture_weight.sum()-1)<1e-8
