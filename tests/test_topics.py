import numpy as np
import pandas as pd
import pytest
from corpus import make_corpus
from topics import setup,fit,validate_text,evaluate

@pytest.fixture(scope='module')
def prepared():
    return setup()


def test_corpus_has_original_disjoint_partitions():
    train,test=make_corpus()
    again,_=make_corpus()
    pd.testing.assert_frame_equal(train,again)
    assert len(train)==160 and len(test)==40
    assert train.text.nunique()==160 and test.text.nunique()==40
    assert set(train.text).isdisjoint(test.text)
    assert set(train.note_id).isdisjoint(test.note_id)
    assert train.groupby('theme').size().tolist()==[40]*4


def test_fitting_receives_only_train_strings(monkeypatch):
    import topics
    original=topics.fit
    train,test=make_corpus()
    def checked(texts):
        assert isinstance(texts,list) and all(isinstance(t,str) for t in texts)
        assert texts==train.text.tolist()
        assert not set(texts)&set(test.text)
        return original(texts)
    monkeypatch.setattr(topics,'fit',checked)
    topics.setup()


def test_actual_model_shapes_and_data_dependent_projection(prepared):
    model,train,_=prepared
    assert model.lda.components_.shape==(4,len(model.vectorizer.vocabulary_))
    assert model.lda.n_iter_==30
    assert model.train_weights.shape==(160,4)
    assert np.allclose(model.train_weights.sum(axis=1),1)
    assert np.all(model.lda.components_>0)
    garden=model.project('compost soil seedlings roots watering garden')['weights']
    music=model.project('piano melody guitar singers rhythm chorus')['weights']
    assert np.allclose(sum(garden),1) and np.min(garden)>=0
    assert np.linalg.norm(np.array(garden)-np.array(music))>.1


def test_oov_never_transforms_into_prior_only_allocation(prepared,monkeypatch):
    model,_,_=prepared
    def forbidden(*args,**kwargs): raise AssertionError('No evidence should not call LDA transform')
    monkeypatch.setattr(model.lda,'transform',forbidden)
    for text in ['quasar nebula galaxy','the and or']:
        result=model.project(text)
        assert result['status']=='no_known_terms' and result['weights'] is None
        assert result['vocabulary_coverage']==0


def test_partial_vocabulary_count_and_no_refit(prepared):
    model,_,_=prepared
    before=model.lda.components_.copy();vocab=model.vectorizer.vocabulary_.copy()
    result=model.project('compost quasar')
    assert result['known_tokens']==1 and result['analyzed_tokens']==2
    assert result['vocabulary_coverage']==.5 and result['status']=='ok'
    assert np.array_equal(before,model.lda.components_) and vocab==model.vectorizer.vocabulary_
    assert 'quasar' not in vocab


@pytest.mark.parametrize('text',['','  ',None,'x'*5001])
def test_invalid_text(text):
    with pytest.raises(ValueError): validate_text(text)


def test_invalid_training_and_topic_controls(prepared):
    model,train,_=prepared
    with pytest.raises(ValueError): fit(train)
    with pytest.raises(ValueError): fit(['hello']*8)
    with pytest.raises(ValueError): model.representative(4)
    with pytest.raises(ValueError): model.top_words(0)


def test_heldout_evaluation_permutation_invariance_and_unknown_counts(prepared):
    model,train,test=prepared
    before=model.lda.components_.copy()
    report,audit=evaluate(model,test)
    mapped=test.assign(theme=test.theme.map({'gardening':'a','cycling':'b','coding':'c','music':'d'}))
    other,_=evaluate(model,mapped)
    assert report['adjusted_rand_index']==other['adjusted_rand_index']
    assert report['evaluated_notes']+report['no_known_terms_notes']==40
    assert len(audit)==report['evaluated_notes'] and np.isfinite(report['heldout_perplexity'])
    assert np.array_equal(before,model.lda.components_)
    unknown=pd.DataFrame({'text':['quasar nebula','galaxy pulsar'],'theme':['a','b']})
    result,rows=evaluate(model,unknown)
    assert result['no_known_terms_notes']==2 and result['adjusted_rand_index'] is None and rows.empty
    with pytest.raises(ValueError): evaluate(model,train)
