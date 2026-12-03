
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datos import FEATURES, NUM, CAT

# -----------------------------------------
# CONFIGURACIÓN
# -----------------------------------------
st.set_page_config(
    page_title="Music AI",
    page_icon="🎵",
    layout="wide"
)

# -----------------------------------------
# ESTILOS
# -----------------------------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101010 0%, #181818 55%, #202020 100%);
    color: #FFFFFF;
}
/* Mensajes de resultados y alertas */
[data-testid="stAlert"] {
    background-color: #D1FAE5 !important;
    border: 1px solid #1DB954 !important;
    border-radius: 12px;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #14532D !important;
}

[data-testid="stHeader"] {
    background: rgba(0,0,0,0);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

h1, h2, h3, p, label {
    color: #FFFFFF;
}

.hero {
    background: linear-gradient(120deg, #14532d, #1DB954);
    padding: 35px;
    border-radius: 20px;
    margin-bottom: 25px;
    color: white;
}

.hero h1 {
    color: white;
    font-size: 42px;
    margin-bottom: 5px;
}

.hero p {
    color: #E5FFE9;
    font-size: 16px;
}

.section-title {
    font-size: 23px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 15px;
}

.song-card {
    background: #282828;
    border: 1px solid #383838;
    border-radius: 15px;
    padding: 20px;
    margin: 10px 0;
}

.song-title {
    font-size: 21px;
    font-weight: bold;
    color: white;
}

.song-artist {
    color: #B3B3B3;
    font-size: 14px;
}

[data-testid="stMetric"] {
    background: #282828;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #383838;
}

[data-testid="stMetricValue"] {
    color: #1DB954;
}

.stButton > button,
.stLinkButton > a {
    background-color: #1DB954;
    color: #101010 !important;
    border: none;
    border-radius: 30px;
    font-weight: bold;
    padding: 10px 22px;
}

.stButton > button:hover,
.stLinkButton > a:hover {
    background-color: #1ED760;
    color: #000000 !important;
    border: none;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 20px;
    border-bottom: 1px solid #383838;
}

.stTabs [data-baseweb="tab"] {
    color: #B3B3B3;
    font-weight: bold;
}

.stTabs [aria-selected="true"] {
    color: #1DB954 !important;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #282828;
    border-color: #444444;
    color: white;
}

[data-testid="stDataFrame"] {
    border: 1px solid #383838;
    border-radius: 12px;
}

hr {
    border-color: #383838;
}

.footer {
    text-align: center;
    color: #888888;
    padding: 30px 0 10px 0;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# -----------------------------------------
# CARGA DE DATOS Y MODELO
# -----------------------------------------
@st.cache_data
def data():
    d = pd.read_csv("canciones_limpias.csv")
    for c in CAT:
        d[c] = d[c].fillna("desconocido").astype(str)
    return d


@st.cache_resource
def load_model():
    return joblib.load("modelo.joblib")


if not all(Path(f).exists() for f in [
    "modelo.joblib",
    "canciones_limpias.csv"
]):
    st.error("No se encontraron los archivos necesarios del proyecto.")
    st.stop()

df = data()
model = load_model()


# -----------------------------------------
# ENCABEZADO
# -----------------------------------------
st.markdown("""
<div class="hero">
    <h1>🎵 Music AI</h1>
    <p>Descubre canciones, explora sus características
    y estima su popularidad mediante Machine Learning.</p>
</div>
""", unsafe_allow_html=True)

# Indicadores generales
a, b, c = st.columns(3)

a.metric("🎶 Canciones disponibles", f"{len(df):,}")
b.metric("🎧 Géneros musicales", f"{df['track_genre'].nunique():,}")
c.metric("🤖 Modelo", "Random Forest / ML")

st.markdown("---")


# -----------------------------------------
# PESTAÑAS
# -----------------------------------------
t1, t2, t3 = st.tabs([
    "🔎 Buscar canciones",
    "🎛️ Simular características",
    "📊 Evaluación del modelo"
])


# =========================================
# PESTAÑA 1: BUSCAR CANCIONES
# =========================================
with t1:

    st.markdown('<div class="section-title">Explora tu música</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])

    with col1:
        q = st.text_input(
            "Buscar por canción o artista",
            placeholder="Ejemplo: Bad Bunny, Taylor Swift..."
        )

    with col2:
        genre = st.selectbox(
            "Género musical",
            ["Todos"] + sorted(df.track_genre.unique().tolist())
        )

    mask = (
        df.track_name.str.contains(
            q, case=False, regex=False, na=False
        )
        |
        df.artists.str.contains(
            q, case=False, regex=False, na=False
        )
    )

    if genre != "Todos":
        mask &= df.track_genre.eq(genre)

    matches = df[mask].sort_values(
        "popularity", ascending=False
    )

    st.caption(f"Se encontraron {len(matches):,} canciones")

    st.dataframe(
        matches[
            ["track_name", "artists", "track_genre", "popularity"]
        ].head(100),
        hide_index=True,
        use_container_width=True
    )

    if not matches.empty:

        st.markdown("### 🎵 Detalles de la canción")

        choices = matches.head(100)

        idx = st.selectbox(
            "Selecciona una canción",
            choices.index,
            format_func=lambda i:
            f'{df.loc[i, "track_name"]} — {df.loc[i, "artists"]}'
        )

        row = df.loc[[idx]]

        pred = float(
            model.predict(row[FEATURES]).clip(0, 100)[0]
        )

        st.markdown(f"""
        <div class="song-card">
            <div class="song-title">{row.track_name.iloc[0]}</div>
            <div class="song-artist">{row.artists.iloc[0]}</div>
            <p>Género: {row.track_genre.iloc[0]}</p>
        </div>
        """, unsafe_allow_html=True)

        a, b, c = st.columns(3)

        a.metric(
            "Popularidad registrada",
            int(row.popularity.iloc[0])
        )

        b.metric(
            "Popularidad estimada",
            f"{pred:.1f} / 100"
        )

        c.metric(
            "Duración",
            f'{row.duration_ms.iloc[0] / 1000:.0f} segundos'
        )

        st.markdown("#### Características musicales")

        st.bar_chart(
            row[
                ["danceability", "energy", "valence", "acousticness"]
            ].T.rename(columns={idx: "Valor"})
        )

        st.link_button(
            "▶ Abrir canción en Spotify",
            "https://open.spotify.com/track/" + row.track_id.iloc[0]
        )

        st.caption(
            "Nota: la canción puede pertenecer al conjunto de "
            "entrenamiento. Esta consulta no mide generalización."
        )

    else:
        st.info("No se encontraron canciones con esos criterios.")


# =========================================
# PESTAÑA 2: SIMULADOR
# =========================================
with t2:

    st.markdown(
        '<div class="section-title">🎛️ Crea una canción simulada</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Modifica las características musicales para obtener "
        "una estimación de popularidad."
    )

    values = {}

    st.markdown("#### Características numéricas")

    col1, col2 = st.columns(2)

    for i, col in enumerate(NUM):

        container = col1 if i % 2 == 0 else col2

        with container:

            v = float(df[col].median())

            values[col] = st.number_input(
                col,
                value=v,
                min_value=0.0 if col != "loudness" else -80.0,
                max_value=(
                    10000000.0 if col == "duration_ms"
                    else 300.0 if col == "tempo"
                    else 10.0 if col == "loudness"
                    else 1.0
                ),
                help=f"Valor de la característica {col}"
            )

    st.markdown("#### Características categóricas")

    col1, col2 = st.columns(2)

    for i, col in enumerate(CAT):

        container = col1 if i % 2 == 0 else col2

        with container:
            values[col] = st.selectbox(
                col,
                sorted(df[col].unique().tolist())
            )

    st.markdown("---")

    if st.button("✨ Predecir popularidad", use_container_width=True):

        prediction = float(
            model.predict(pd.DataFrame([values]))[0].clip(0, 100)
        )

        st.markdown("### Resultado de la predicción")

        st.metric(
            "Popularidad estimada",
            f"{prediction:.1f} / 100"
        )

        st.progress(int(round(prediction)))

        if prediction >= 70:
            st.success("El modelo estima una popularidad alta.")
        elif prediction >= 40:
            st.info("El modelo estima una popularidad intermedia.")
        else:
            st.warning("El modelo estima una popularidad baja.")

        st.caption(
            "Resultado estimado por el modelo, no representa "
            "reproducciones reales ni éxito comercial."
        )


# =========================================
# PESTAÑA 3: EVALUACIÓN
# =========================================
with t3:

    st.markdown(
        '<div class="section-title">📊 Evaluación del modelo</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Consulta los resultados obtenidos durante el entrenamiento "
        "y la evaluación de los modelos."
    )

    for f in ["validacion.csv", "prueba.csv"]:

        if Path(f).exists():

            st.subheader(f.replace(".csv", "").capitalize())

            st.dataframe(
                pd.read_csv(f),
                hide_index=True,
                use_container_width=True
            )

    st.markdown("### Visualizaciones del proyecto")

    for f in [
        "distribucion.png",
        "comparacion.png",
        "importancia.png"
    ]:

        if Path(f).exists():
            st.image(f, use_container_width=True)


# --------------
# PIE DE PÁGINA
# -------------
st.markdown("""
<div class="footer">
    🎵 Music AI · Proyecto académico de Machine Learning
    <br>
    Datos históricos de Spotify · Estimación de popularidad
</div>
""", unsafe_allow_html=True)
