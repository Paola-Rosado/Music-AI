import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datos import FEATURES, NUM, CAT
st.set_page_config(page_title='Music AI',page_icon='🎵',layout='wide')
st.title('🎵 Music AI')
st.caption('Consulta de canciones y estimación de popularidad histórica · Proyecto académico')
@st.cache_data
def data():
    d=pd.read_csv('canciones_limpias.csv')
    for c in CAT: d[c]=d[c].fillna('desconocido').astype(str)
    return d
@st.cache_resource
def load_model(): return joblib.load('modelo.joblib')
if not all(Path(f).exists() for f in ['modelo.joblib','canciones_limpias.csv']):
    st.error('Ejecuta primero el notebook y extrae resultados_music_ai.zip en esta carpeta.')
    st.stop()
df=data(); model=load_model()
t1,t2,t3=st.tabs(['Buscar canciones','Simular características','Evaluación'])
with t1:
    q=st.text_input('Canción o artista')
    genre=st.selectbox('Género',['Todos']+sorted(df.track_genre.unique().tolist()))
    mask=df.track_name.str.contains(q,case=False,regex=False,na=False)|df.artists.str.contains(q,case=False,regex=False,na=False)
    if genre!='Todos': mask &= df.track_genre.eq(genre)
    matches=df[mask].sort_values('popularity',ascending=False)
    st.write(f'{len(matches):,} coincidencias')
    st.dataframe(matches[['track_name','artists','track_genre','popularity']].head(100),hide_index=True)
    if not matches.empty:
        choices=matches.head(100)
        idx=st.selectbox('Selecciona una canción',choices.index,format_func=lambda i: f'{df.loc[i,"track_name"]} — {df.loc[i,"artists"]}')
        row=df.loc[[idx]]
        pred=float(model.predict(row[FEATURES]).clip(0,100)[0])
        a,b,c=st.columns(3)
        a.metric('Popularidad registrada',int(row.popularity.iloc[0])); b.metric('Popularidad estimada',f'{pred:.1f}'); c.metric('Duración (s)',f'{row.duration_ms.iloc[0]/1000:.0f}')
        st.bar_chart(row[['danceability','energy','valence','acousticness']].T.rename(columns={idx:'Valor'}))
        st.link_button('Abrir en Spotify','https://open.spotify.com/track/'+row.track_id.iloc[0])
        st.caption('La canción puede pertenecer al conjunto de entrenamiento; esta consulta no mide generalización.')
with t2:
    st.write('Modifica las características para simular una canción.')
    values={}
    for col in NUM:
        v=float(df[col].median()); values[col]=st.number_input(col,value=v,min_value=0.0 if col!='loudness' else -80.0,max_value=10000000.0 if col=='duration_ms' else 300.0 if col=='tempo' else 10.0 if col=='loudness' else 1.0)
    for col in CAT: values[col]=st.selectbox(col,sorted(df[col].unique().tolist()))
    if st.button('Predecir popularidad'):
        st.metric('Estimación',f'{model.predict(pd.DataFrame([values]))[0].clip(0,100):.1f} / 100')
with t3:
    for f in ['validacion.csv','prueba.csv']:
        if Path(f).exists():
            st.subheader(f.replace('.csv','').capitalize()); st.dataframe(pd.read_csv(f),hide_index=True)
    for f in ['distribucion.png','comparacion.png','importancia.png']:
        if Path(f).exists(): st.image(f)
    st.caption('Datos históricos; no predice reproducciones futuras ni garantiza éxito comercial.')
