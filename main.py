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
    "🧠 4. AI 감성 예측",
])

with tab1:
    st.subheader(f"{selected_years[0]}년 ~ {selected_years[1]}년 AI 기사 건수 및 인식 변화")

    yearly_count = filtered_df["Year"].value_counts().sort_index().reset_index()
    yearly_count.columns = ["연도", "기사 건수"]

    yearly_mood = filtered_df.groupby("Year")["AI Mood"].mean().reset_index()
    yearly_mood.columns = ["연도", "평균 인식 점수"]

    c1, c2 = st.columns(2)
    with c1:
        fig_cnt = px.bar(
            yearly_count, x="연도", y="기사 건수",
            title="연도별 AI 관련 기사 건수",
            color_discrete_sequence=["#2563eb"],
        )
        st.plotly_chart(fig_cnt, use_container_width=True)

    with c2:
        fig_mood = px.line(
            yearly_mood, x="연도", y="평균 인식 점수", markers=True,
            title="연도별 평균 AI 인식 점수 (1~5점)",
            color_discrete_sequence=["#dc2626"],
        )
        fig_mood.add_hline(y=3.0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig_mood, use_container_width=True)

    st.info(
        "**📌 그래프 해석**\n\n"
        "* 1980~90년대 연 100건 내외였던 기사가\n"
        "* 2015년에는 **900건 이상**으로 급증했습니다.\n"
        "* 평균 인식 점수는 3.1~3.4점(약간 긍정~중립)이나,\n"
        "* 기술 발전과 함께 기대와 우려가 교차합니다."
    )

    section_map = {
        "Technology": "기술",
        "Business": "경제·비즈니스",
        "Science": "과학",
        "Opinion": "오피니언·사설",
        "Arts": "문화·예술",
        "U.S.": "미국 사회",
        "World": "국제",
        "New York and Region": "지역 뉴스",
        "Health": "건강·의료",
        "Sports": "스포츠",
        "Movies": "영화",
        "Books": "도서",
    }
    top_sec = filtered_df["NYT section"].value_counts().head(7).reset_index()
    top_sec.columns = ["섹션명", "기사 건수"]
    top_sec["섹션"] = top_sec["섹션명"].map(lambda x: section_map.get(x, x))
    top_sec = top_sec.sort_values("기사 건수", ascending=True)

    fig_sec = px.bar(
        top_sec, x="기사 건수", y="섹션", orientation="h",
        title="AI를 가장 많이 다룬 상위 7개 뉴스 섹션",
        color_discrete_sequence=["#0d9488"],
    )
    st.plotly_chart(fig_sec, use_container_width=True)

with tab2:
    st.subheader("사람들은 AI의 어떤 점을 기대하고 우려할까?")

    neg_map = {
        "Controling AI (negative)": "AI 통제 불능",
        "Cyborg (negative)": "인간-기계 융합",
        "Ethics (negative)": "윤리·도덕성 문제",
        "Military (negative)": "군사·무기화 위험",
        "Progress (negative)": "기술 발전 부작용",
        "Singularity (negative)": "특이점(인간 추월)",
        "Work (negative)": "일자리 감소·대체",
    }
    pos_map = {
        "Cyborg (positive)": "신체 능력 향상",
        "Decisions (positive)": "의사결정 지원",
        "Education (positive)": "교육 분야 혁신",
        "Entertain (positive)": "오락·엔터테인먼트",
        "Healthcare (positive)": "의료·건강 발전",
        "Singularity (positive)": "초지능을 통한 도약",
        "Transportation (positive)": "교통·자율주행 혁신",
        "Work (positive)": "업무 효율 향상",
    }

    neg_data = []
    for col, label in neg_map.items():
        if col in filtered_df.columns:
            val = int(pd.to_numeric(filtered_df[col], errors="coerce").sum())
            neg_data.append({"요인": label, "언급 횟수": val})
    neg_df = pd.DataFrame(neg_data).sort_values("언급 횟수", ascending=True)

    pos_data = []
    for col, label in pos_map.items():
        if col in filtered_df.columns:
            val = int(pd.to_numeric(filtered_df[col], errors="coerce").sum())
            pos_data.append({"요인": label, "언급 횟수": val})
    pos_df = pd.DataFrame(pos_data).sort_values("언급 횟수", ascending=True)

    col_n, col_p = st.columns(2)
    with col_n:
        fig_neg = px.bar(
            neg_df, x="언급 횟수", y="요인", orientation="h",
            title="⚠️ 주요 우려(부정) 요인",
            color_discrete_sequence=["#ef4444"],
        )
        st.plotly_chart(fig_neg, use_container_width=True)

    with col_p:
        fig_pos = px.bar(
            pos_df, x="언급 횟수", y="요인", orientation="h",
            title="✨ 주요 기대(긍정) 요인",
            color_discrete_sequence=["#10b981"],
        )
        st.plotly_chart(fig_pos, use_container_width=True)

    st.success(
        "**💡 핵심 인사이트**\n\n"
        "* **일자리(Work)**는 기대와 우려 양쪽에서\n"
        "  모두 상위권에 등장합니다.\n"
        "* 생산성 향상에 대한 기대와 일자리 대체에 대한\n"
        "  불안이 동시에 존재합니다."
    )

with tab3:
    st.subheader("AI 시대의 핵심 사회 문제와 해결 과제")

    st.markdown("### 🚨 1) 일자리 대체와 양극화")
    st.write("* **현상:** 단순 업무뿐 아니라 전문직도 AI가 대체")
    st.write("* **문제:** 기술 활용 능력에 따른 소득 격차 심화")
    st.write("* **해결:** AI 리터러시 교육 및 직무 재교육 확대")

    st.markdown("### ⚖️ 2) 알고리즘 편향성과 윤리 문제")
    st.write("* **현상:** 학습 데이터의 편견을 그대로 반영")
    st.write("* **문제:** 딥페이크 범죄, 저작권 침해, 책임 불명확")
    st.write("* **해결:** 데이터 검증 강화 및 AI 윤리 법안 마련")

    st.markdown("### 🛡️ 3) 군사·안보 위협과 통제권")
    st.write("* **현상:** 자율살상무기 및 사이버 공격 기술 발전")
    st.write("* **문제:** 오작동·해킹 시 대규모 인명 피해 위험")
    st.write("* **해결:** 국제 규제 협약 및 인간 중심 통제 원칙")

with tab4:
    st.subheader("머신러닝 감성 예측 모델 & 핵심 단어")

    @st.cache_resource
    def train_model(data):
        temp = data.copy()
        temp["is_positive"] = (temp["AI Mood"] >= 4).astype(int)
        X_
