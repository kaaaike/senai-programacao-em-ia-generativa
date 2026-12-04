import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import streamlit as st
from LeIA import SentimentIntensityAnalyzer

for pkg, path in [
    ("punkt", "tokenizers/punkt"),
    ("stopwords", "corpora/stopwords"),
    ("punkt_tab", "tokenizers/punkt_tab"),
]:
  try:
    nltk.data.find(path)
  except LookupError:
    nltk.download(pkg, quiet=True)

@st.cache_resource
def carregar_analisador():
  return SentimentIntensityAnalyzer()

st.title("Análise de sentimento")

texto = st.text_input("Digite um texto")

if texto:
  tokens = word_tokenize(texto, language="portuguese")
  stop_pt = set(stopwords.words("portuguese"))
  texto_limpo = [p for p in tokens if p.lower() not in stop_pt]

  st.write("Frase analisada:", texto)
  st.write("Tokens:", tokens)
  st.write("Limpo:", texto_limpo)

  sia = carregar_analisador()
  sentimento = sia.polarity_scores(texto)
  score_ = sentimento["compound"]

  st.write("Scores:", sentimento)

  if st.button("Analisar"):
    if score_ >= 0.22:
      st.success("Positivo")
    elif score_ <= -0.1:
      st.error("Negativo")
    else:
      st.info("Neutro")