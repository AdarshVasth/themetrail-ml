import json
import pandas as pd
import streamlit as st
from topics import setup,evaluate

st.set_page_config(page_title='ThemeTrail ML',page_icon='📚',layout='wide')
st.title('ThemeTrail ML')
st.caption('Unsupervised topic discovery · original fictional community notes · local CPU')
st.info('LDA learns word co-occurrence themes without authored theme labels. Topic numbers are arbitrary. Mixture weights describe this fitted text model, not calibrated category probabilities or human meaning.')

@st.cache_resource
def trained():
    return setup()

model,train,test=trained()
st.subheader('Learned topics and representative training notes')
st.dataframe(model.top_words())
topic=st.selectbox('Inspect topic',[1,2,3,4])
st.dataframe(model.representative(topic-1).round(4))
st.subheader('Project a new note')
text=st.text_area('English note, up to 5,000 characters','We watered the seedlings and mixed compost into the garden soil.',max_chars=5000)
if text.strip():
    result=model.project(text)
    st.metric('Known vocabulary coverage',f"{result['vocabulary_coverage']:.0%}")
    st.caption(f"{result['known_tokens']} of {result['analyzed_tokens']} analyzed token occurrences matched the training vocabulary after preprocessing. This is not a confidence score.")
    if result['status']=='no_known_terms':
        st.warning('No known terms remain after preprocessing. No topic allocation is shown; a prior-only vector would be misleading.')
    else:
        table=pd.DataFrame({'topic':[f'Topic {i+1}' for i in range(4)],'mixture_weight':result['weights']}).set_index('topic')
        st.dataframe(table.round(4));st.bar_chart(table)
        if result['vocabulary_coverage']<.5:
            st.warning('Less than half the analyzed vocabulary is known. Interpret this allocation cautiously; unknown words are ignored.')
    st.download_button('Download analysis JSON',json.dumps(result,indent=2),'themetrail-analysis.json','application/json')
else:
    st.warning('Enter a nonempty note to inspect its allocation.')
with st.expander('Fixed synthetic evaluation and limits'):
    report,_=evaluate(model,test)
    st.json(report)
    st.write('160 training notes and 40 held-out notes share an original fragment grammar, with no exact duplicate full notes across partitions. Theme labels are used only for adjusted Rand evaluation, never fitting. Four topics were fixed by this teaching design, not discovered as an optimal topic count.')
    st.write('ARI compares dominant-topic groups with authored themes and ignores topic-number permutations. It is not classification accuracy. Perplexity is the library’s variational-bound diagnostic under this fixed vocabulary; lower does not prove better semantic topics. Short texts, mixed themes, spelling changes and unknown vocabulary can fail. No real corpus or deployment validation is claimed.')
