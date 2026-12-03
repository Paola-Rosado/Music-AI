import pandas as pd
import numpy as np
from pathlib import Path
URL = 'https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv'
NUM = ['duration_ms','danceability','energy','loudness','speechiness','acousticness','instrumentalness','liveness','valence','tempo']
CAT = ['track_genre','explicit','key','mode','time_signature']
FEATURES = NUM + CAT
TARGET = 'popularity'
def load_raw():
    return pd.read_csv('dataset.csv' if Path('dataset.csv').exists() else URL)
def clean(raw):
    d = raw.drop(columns=['Unnamed: 0'], errors='ignore').copy()
    d = d.dropna(subset=['track_id','track_name','artists',TARGET])
    for c in NUM + [TARGET]:
        d[c] = pd.to_numeric(d[c], errors='coerce')
    d = d[d[TARGET].between(0,100) & (d.duration_ms > 0)]
    for c in ['danceability','energy','speechiness','acousticness','instrumentalness','liveness','valence']:
        d[c] = d[c].where(d[c].between(0,1))
    d['tempo'] = d.tempo.where(d.tempo.between(0,300))
    for c in CAT:
        d[c] = d[c].fillna('desconocido').astype(str)
    return d.drop_duplicates('track_id').reset_index(drop=True)
