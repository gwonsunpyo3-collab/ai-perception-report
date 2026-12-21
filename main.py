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

st.title("🤖 AI에 대한 대중의 인식 변화와 사회 문제 분석")
st.caption("학번: 20103 | 출처: Kaggle (NYT 기사, 1986~2016)")

@st.cache_data
def load_data():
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

raw_shape, df = load_data()

st.sidebar.header("🔎 분석 기간 설정")
min_y = int(df["Year"].min())
max_y = int(df["Year"].max())
years = st.sidebar.slider("연도 범위", min_y, max_y, (min_y, max_y))
fdf = df[(df["Year"] >= years[0]) & (df["Year"] <= years[1])].copy()

st.sidebar.markdown("---")
st.sidebar.write(f"선택 기간: {years[0]}년 ~ {years[1]}년")
st.sidebar.write(f"분석 기사: {len(fdf):,}건")

c1, c2, c3, c4 = st.columns(4)
c1.metric("원본 데이터", f"{raw_shape[0]:,}행 × {raw_shape[1]}열")
c2.metric("분석 기사 수", f"{len(fdf):,}건")
c3.metric("평균 인식 점수", f"{fdf['AI Mood'].mean():.2f} / 5.0")
pos_pct = (fdf["AI Mood"] >= 4).mean() * 100
c4.metric("긍정 기사 비율", f"{pos_pct:.1f}%")

st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 1. 연도별 추이",
    "⚖️ 2. 기대 vs 우려",
    "🌍 3. 사회 문제",
    "🧠 4. AI 감성 예측",
])

with tab1:
    st.subheader(f"{years[0]}~{years[1]}년 기사 건수 및 인식 변화")

    yc = fdf["Year"].value_counts().sort_index().reset_index()
    yc.columns = ["연도", "기사 건수"]

    ym = fdf.groupby("Year")["AI Mood"].mean().reset_index()
    ym.columns = ["연도", "평균 점수"]

    col1, col2 = st.columns(2)
    with col1:
        fig1 = px.bar(yc, x="연도", y="기사 건수", title="연도별 기사 수")
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        fig2 = px.line(ym, x="연도", y="평균 점수", markers=True, title="평균 인식 점수")
        fig2.add_hline(y=3.0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig2, use_container_width=True)

    st.info("2010년대 이후 AI 관련 기사가 급증했으며, 평균 점수는 3.1~3.4점 수준입니다.")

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
    ts.columns = ["원본", "기사 건수"]
    ts["섹션"] = ts["원본"].map(lambda x: sec_map.get(x, x))
    ts = ts.sort_values("기사 건수")

    fig3 = px.bar(
        ts, x="기사 건수", y="섹션", orientation="h",
        title="상위 7개 뉴스 섹션",
    )
    st.plotly_chart(fig3, use_container_width=True)

with tab2:
    st.subheader("AI에 대한 기대 vs 우려 요인 비교")

    neg_cols = {
        "Controling AI (negative)": "AI 통제 불능",
        "Cyborg (negative)": "인간-기계 융합",
        "Ethics (negative)": "윤리 문제",
        "Military (negative)": "군사·무기화",
        "Progress (negative)": "발전 부작용",
        "Singularity (negative)": "특이점 위험",
        "Work (negative)": "일자리 감소",
    }
    pos_cols = {
        "Cyborg (positive)": "신체 능력 향상",
        "Decisions (positive)": "의사결정 지원",
        "Education (positive)": "교육 혁신",
        "Entertain (positive)": "엔터테인먼트",
        "Healthcare (positive)": "의료·건강",
        "Singularity (positive)": "초지능 도약",
        "Transportation (positive)": "교통·자율주행",
        "Work (positive)": "업무 효율 향상",
    }

    nd = []
    for k, v in neg_cols.items():
        if k in fdf.columns:
            s = int(pd.to_numeric(fdf[k], errors="coerce").sum())
            nd.append({"요인": v, "횟수": s})
    ndf = pd.DataFrame(nd).sort_values("횟수")

    pd_list = []
    for k, v
