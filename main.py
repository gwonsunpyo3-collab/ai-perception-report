import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from deep_translator import GoogleTranslator

# 페이지 기본 설정
st.set_page_config(page_title="AI 대중 인식 및 사회 문제 심층 분석 리포트", layout="wide")

# 상단 타이틀
st.title("🤖 인공지능(AI)에 대한 대중의 인식 변화와 사회 문제 분석")
st.caption("학번: 20103 | 데이터 출처: Kaggle (Public Perception of AI - 뉴욕타임스 기사 기반, 1986~2016)")

# 1. 데이터 불러오기 및 전처리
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

# 사이드바 필터
st.sidebar.header("🔎 분석 기간 설정")
min_year, max_year = int(df["Year"].min()), int(df["Year"].max())
selected_years = st.sidebar.slider("연도 범위를 조절해 보세요", min_year, max_year, (min_year, max_year))
filtered_df = df[(df["Year"] >= selected_years[0]) & (df["Year"] <= selected_years[1])].copy()

st.sidebar.markdown("---")
st.sidebar.markdown(f"**선택 기간:** {selected_years[0]}년 ~ {selected_years[1]}년")
st.sidebar.markdown(f"**분석 기사 수:** {len(filtered_df):,}건")
st.sidebar.info("💡 그래프 위에 마우스를 올리면 정확한 수치를 볼 수 있습니다.")

# 상단 핵심 지표 (KPI 카드)
col1, col2, col3, col4 = st.columns(4)
col1.metric("원본 데이터 크기", f"{raw_shape[0]:,}행 × {raw_shape[1]}열")
col2.metric("분석 대상 기사 수", f"{len(filtered_df):,}건")
col3.metric("평균 AI 인식 점수", f"{filtered_df['AI Mood'].mean():.2f} / 5.0")
pos_ratio = (filtered_df["AI Mood"] >= 4).mean() * 100
col4.metric("긍정적 기사 비율 (4~5점)", f"{pos_ratio:.1f}%")

st.markdown("---")

# 4개 탭 구성
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 1. 연도별 추이 & 섹션 분석",
    "⚖️ 2. 기대 vs 우려 요인 비교",
    "🌍 3. AI가 가져온 사회 문제 심층 해설",
    "🧠 4. AI 감성 예측 모델 & 키워드",
])

# ==================== TAB 1: 연도별 추이 ====================
with tab1:
    st.subheader(f"1. {selected_years[0]}년 ~ {selected_years[1]}년 AI 기사 건수 및 대중 인식 변화")

    yearly_count = filtered_df["Year"].value_counts().sort_index().reset_index()
    yearly_count.columns = ["연도", "기사 건수"]

    yearly_mood = filtered_df.groupby("Year")["AI Mood"].mean().reset_index()
    yearly_mood.columns = ["연도", "평균 인식 점수"]

    c1, c2 = st.columns(2)
    with c1:
        fig_cnt = px.bar(
            yearly_count,
            x="연도",
            y="기사 건수",
            title="연도별 AI 관련 기사 건수",
            color_discrete_sequence=["#2563eb"],
        )
        fig_cnt.update_layout(xaxis_title="연도", yaxis_title="기사 건수(건)")
        st.plotly_chart(fig_cnt, use_container_width=True)

    with c2:
        fig_mood = px.line(
            yearly_mood,
            x="연도",
            y="평균 인식 점수",
            markers=True,
            title="연도별 평균 AI 인식 점수 (1점: 매우 부정 ~ 5점: 매우 긍정)",
            color_discrete_sequence=["#dc2626"],
        )
        fig_mood.add_hline(y=3.0, line_dash="dash", line_color="gray", annotation_text="중립 기준선 (3.0)")
        fig_mood.update_layout(xaxis_title="연도", yaxis_title="평균 인식 점수(점)")
        st.plotly_chart(fig_mood, use_container_width=True)

    st.info(
        "**📌 그래프 해석 (무엇을 알 수 있을까?)**\n\n"
        "* **기사 수의 폭발적 증가:** 1980~90년대에는 연 100건 내외였던 AI 기사가 2010년대 이후 급증하여 **2015년에는 9
