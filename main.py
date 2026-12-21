import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from deep_translator import GoogleTranslator

st.set_page_config(page_title="AI 대중 인식 분석", layout="wide")

st.title("AI에 대한 대중의 인식 변화와 사회 문제 분석")
st.caption("학번: 20103 | 데이터 출처: Kaggle (NYT 기사 기반, 1986~2016)")

@st.cache_data
def load_and_clean_data():
    df = pd.read_csv(
        "robot-ai-all-public.csv",
        encoding="latin1",
        low_memory=False,
    )
    raw_shape = df.shape
    df = df.iloc[:, :27]
    df["Article Date"] = pd.to_datetime(
        df["Article Date"], errors="coerce"
    )
    df = df.dropna(subset=["Article Date"])
    df = df.sort_values("Article Date").reset_index(drop=True)
    df["Year"] = df["Article Date"].dt.year
    df["AI Mood"] = pd.to_numeric(df["AI Mood"], errors="coerce")
    df = df.dropna(subset=["AI Mood", "Paragraph"])
    return raw_shape, df

raw_shape, df = load_and_clean_data()

st.sidebar.header("분석 기간 설정")
min_y = int(df["Year"].min())
max_y = int(df["Year"].max())
years = st.sidebar.slider("연도 범위", min_y, max_y, (min_y, max_y))
fdf = df[(df["Year"] >= years[0]) & (df["Year"] <= years[1])].copy()

st.sidebar.markdown("---")
st.sidebar.write(f"선택 기간: {years[0]}년 ~ {years[1]}년")
st.sidebar.write(f"분석 기사 수: {len(fdf):,}건")

col1, col2, col3, col4 = st.columns(4)
col1.metric("원본 데이터", f"{raw_shape[0]:,}행 x {raw_shape[1]}열")
col2.metric("분석 기사 수", f"{len(fdf):,}건")
col3.metric("평균 인식 점수", f"{fdf['AI Mood'].mean():.2f} / 5.0")
pos_ratio = (fdf["AI Mood"] >= 4).mean() * 100
col4.metric("긍정 기사 비율", f"{pos_ratio:.1f}%")

st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. 연도별 추이",
    "2. 기대 vs 우려",
    "3. 사회 문제 해설",
    "4. AI 감성 예측",
])

with tab1:
    st.subheader(f"{years[0]}년 ~ {years[1]}년 기사 건수 및 인식 변화")

    yc = fdf["Year"].value_counts().sort_index().reset_index()
    yc.columns = ["연도", "기사 건수"]

    ym = fdf.groupby("Year")["AI Mood"].mean().reset_index()
    ym.columns = ["연도", "평균 점수"]

    c1, c2 = st.columns(2)
    with c1:
        fig_cnt = px.bar(
            yc, x="연도", y="기사 건수",
            title="연도별 AI 관련 기사 건수",
            color_discrete_sequence=["#2563eb"],
        )
        st.plotly_chart(fig_cnt, use_container_width=True)

    with c2:
        fig_mood = px.line(
            ym, x="연도", y="평균 점수", markers=True,
            title="연도별 평균 AI 인식 점수 (1~5점)",
            color_discrete_sequence=["#dc2626"],
        )
        fig_mood.add_hline(y=3.0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig_mood, use_container_width=True)

    st.info(
        "1980~90년대 연 100건 내외였던 기사가 "
        "2015년에는 900건 이상으로 급증했습니다. "
        "평균 점수는 3.1~3.4점 수준을 유지합니다."
    )

    sec_map = {
        "Technology": "기술",
        "Business": "경제·비즈니스",
        "Science": "과학",
        "Opinion": "오피니언",
        "Arts": "문화·예술",
        "U.S.": "미국 사회",
        "World": "국제",
        "Health": "건강·의료",
    }
    ts = fdf["NYT section"].value_counts().head(7).reset_index()
    ts.columns = ["섹션명", "기사 건수"]
    ts["섹션"] = ts["섹션명"].map(lambda x: sec_map.get(x, x))
    ts = ts.sort_values("기사 건수", ascending=True)

    fig_sec = px.bar(
        ts, x="기사 건수", y="섹션", orientation="h",
        title="AI를 가장 많이 다룬 상위 7개 뉴스 섹션",
        color_discrete_sequence=["#0d9488"],
    )
    st.plotly_chart(fig_sec, use_container_width=True)

with tab2:
    st.subheader("AI에 대한 기대 vs 우려 요인 비교")

    neg_map = {
        "Controling AI (negative)": "AI 통제 불능",
        "Cyborg (negative)": "인간-기계 융합",
        "Ethics (negative)": "윤리·도덕성 문제",
        "Military (negative)": "군사·무기화 위험",
        "Progress (negative)": "기술 발전 부작용",
        "Singularity (negative)": "특이점 위험",
        "Work (negative)": "일자리 감소·대체",
    }
    pos_map = {
        "Cyborg (positive)": "신체 능력 향상",
        "Decisions (positive)": "의사결정 지원",
        "Education (positive)": "교육 분야 혁신",
        "Entertain (positive)": "엔터테인먼트",
        "Healthcare (positive)": "의료·건강 발전",
        "Singularity (positive)": "초지능 도약",
        "Transportation (positive)": "교통·자율주행",
        "Work (positive)": "업무 효율 향상",
    }
