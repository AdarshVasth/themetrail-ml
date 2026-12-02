import json
from pathlib import Path
from topics import setup,evaluate

if __name__=='__main__':
    model,train,test=setup()
    report,audit=evaluate(model,test)
    report.update({'train_notes':len(train),'vocabulary_size':len(model.vectorizer.vocabulary_),
                   'topics':4,'lda_passes':model.lda.n_iter_})
    out=Path(__file__).resolve().parent/'data';out.mkdir(exist_ok=True)
    train.to_csv(out/'train_notes.csv',index=False)
    test.to_csv(out/'test_notes.csv',index=False)
    model.top_words().to_csv(out/'learned_topics.csv')
    audit.to_csv(out/'test_allocations.csv',index=False,float_format='%.6f')
    (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2,allow_nan=False))
