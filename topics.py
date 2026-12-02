"""Unsupervised LDA topic discovery with explicit unknown-vocabulary handling."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics import adjusted_rand_score
from corpus import make_corpus


def validate_text(text):
    if not isinstance(text,str) or not text.strip() or len(text)>5000:
        raise ValueError('Provide nonempty text up to 5,000 characters')
    return text.strip()


@dataclass
class TopicModel:
    vectorizer: CountVectorizer
    lda: LatentDirichletAllocation
    train_texts: tuple
    train_weights: np.ndarray

    def top_words(self,n=8):
        if not isinstance(n,int) or not 1<=n<=20:
            raise ValueError('Use 1–20 top words')
        names=self.vectorizer.get_feature_names_out()
        return pd.DataFrame([{'topic':f'Topic {i+1}',
            'top_words':', '.join(names[np.argsort(-row,kind='stable')[:n]])}
            for i,row in enumerate(self.lda.components_)]).set_index('topic')

    def representative(self,topic):
        if not isinstance(topic,(int,np.integer)) or not 0<=topic<self.lda.n_components:
            raise ValueError('Invalid topic number')
        ids=np.argsort(-self.train_weights[:,topic],kind='stable')[:3]
        return pd.DataFrame({'training_note':[self.train_texts[i] for i in ids],
                             'topic_weight':self.train_weights[ids,topic]})

    def project(self,text):
        text=validate_text(text)
        tokens=self.vectorizer.build_analyzer()(text)
        known=sum(token in self.vectorizer.vocabulary_ for token in tokens)
        coverage=known/len(tokens) if tokens else 0.
        if known==0:
            return {'status':'no_known_terms','known_tokens':0,'analyzed_tokens':len(tokens),
                    'vocabulary_coverage':0.,'weights':None}
        counts=self.vectorizer.transform([text])
        weights=self.lda.transform(counts)[0]
        return {'status':'ok','known_tokens':known,'analyzed_tokens':len(tokens),
                'vocabulary_coverage':float(coverage),'weights':weights.tolist()}


def fit(texts):
    # Accept text only: authored themes/IDs/split labels cannot enter the API.
    if not isinstance(texts,(list,tuple)) or len(texts)<8:
        raise ValueError('Need a list/tuple of at least eight notes')
    clean=tuple(validate_text(t) for t in texts)
    if len(set(clean))!=len(clean):
        raise ValueError('Exact duplicate training notes are not allowed')
    vectorizer=CountVectorizer(lowercase=True,stop_words='english',min_df=2,max_df=.95,max_features=800)
    counts=vectorizer.fit_transform(clean)
    if counts.shape[1]<8 or (np.asarray(counts.sum(axis=1)).ravel()==0).any():
        raise ValueError('Need sufficient recurring vocabulary and nonempty count rows')
    lda=LatentDirichletAllocation(n_components=4,max_iter=30,learning_method='batch',
                                 random_state=7,n_jobs=1,evaluate_every=-1)
    weights=lda.fit_transform(counts)
    return TopicModel(vectorizer,lda,clean,weights)


def evaluate(model,test):
    if not {'text','theme'}<=set(test) or len(test)==0:
        raise ValueError('Need held-out text and evaluation-only authored themes')
    texts=[validate_text(t) for t in test.text]
    if set(texts)&set(model.train_texts):
        raise ValueError('Held-out notes must not duplicate training text')
    counts=model.vectorizer.transform(texts)
    known=np.asarray(counts.sum(axis=1)).ravel()>0
    if not known.any():
        return {'test_notes':len(test),'evaluated_notes':0,'no_known_terms_notes':len(test),
                'adjusted_rand_index':None,'one_topic_reference_ari':None,'heldout_perplexity':None},pd.DataFrame()
    weights=model.lda.transform(counts[known])
    dominant=weights.argmax(axis=1)
    themes=test.theme.to_numpy()[known]
    report={'test_notes':len(test),'evaluated_notes':int(known.sum()),'no_known_terms_notes':int((~known).sum()),
            'adjusted_rand_index':float(adjusted_rand_score(themes,dominant)),
            'one_topic_reference_ari':float(adjusted_rand_score(themes,np.zeros(len(themes),dtype=int))),
            'heldout_perplexity':float(model.lda.perplexity(counts[known]))}
    audit=pd.DataFrame({'text':np.array(texts)[known],'authored_theme':themes,'dominant_topic':dominant+1})
    for i in range(4): audit[f'topic_{i+1}_weight']=weights[:,i]
    return report,audit


def setup():
    train,test=make_corpus()
    return fit(train.text.tolist()),train,test
