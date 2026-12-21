import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from deep_translator import GoogleTranslator

st.set_page_config(page_title="AI 대중 인식 분석 리포트", layout="wide")

st.title("🤖 인공지능(AI)에 대한 대중의 인식 변화와 사회 문제 분석")
st.caption("학번: 20103 | 데이터 출처: Kaggle (NYT 기사 기반, 1986~2016)")

@st.cache_data
def load_and_clean_data():
    df = pd.read_csv("robot-ai-all-public.csv", encoding="latin1", low_memory=False)
    raw_shape = df.shape
    df = df.iloc[:, :27]
    df["Article Date"] = pd.to_datetime(df["Article Date"], errors="coerce")
    df = df.dropna(subset=["Article Date"])
    df = df.sort_values(by="Article Date", ascending=True).reset_index(drop=True)
    df["Year"] = df["Article Date"].dt.year
    df["AI Mood"] = pd.to_numeric(df["AI Mood"], errors="coerce")
    df = df.dropna(subset=["AI Mood", "Paragraph"])
    return raw_shape, df

raw_shape, df = load_and_clean_data()

st.sidebar.header("🔎 분석 기간 설정")
min_year, max_year = int(df["Year"].min()), int(df["Year"].max())
selected_years = st.sidebar.slider("연도 범위", min_year, max_year, (min_year, max_year))
filtered_df = df[(df["Year"] >= selected_years[0]) & (df["Year"] <= selected_years[1])].copy()

st.sidebar.markdown("---")
st.sidebar.markdown(f"**선택 기간:** {selected_years[0]}년 ~ {selected_years[1]}년")
st.sidebar.markdown(f"**분석 기사 수:** {len(filtered_df):,}건")

col1, col2, col3, col4 = st.columns(4)
col1.metric("원본 데이터 크기", f"{raw_shape[0]:,}행 × {raw_shape[1]}열")
col2.metric("분석 대상 기사 수", f"{len(filtered_df):,}건")
col3.metric("평균 AI 인식 점수", f"{filtered_df['AI Mood'].mean():.2f} / 5.0")
pos_ratio = (filtered_df["AI Mood"] >= 4).mean() * 100
col4.metric("긍정적 기사 비율", f"{pos_ratio:.1f}%")

st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 1. 연도별 추이",
    "⚖️ 2. 기대 vs 우려",
    "🌍 3. 사회 문제 해설",
