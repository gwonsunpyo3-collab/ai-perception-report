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
st.title("🤖 AI 대중 인식 변화와 사회 문제 분석")
st.caption("학번: 20103 | 출처: Kaggle (NYT 기사, 1986~2016)")

@st.cache_data
def load_data():
    df = pd.read_csv("robot-ai-all-public.csv", encoding="latin1", low_memory=False)
    rs = df.shape
    df = df.iloc[:, :27]
    df["Article Date"] = pd.to_datetime(df["Article Date"], errors="coerce")
    df = df.dropna(subset=["Article Date"]).sort_values("Article Date").reset_index(drop=True)
    df["Year"] = df["Article Date"].dt.year
    df["AI Mood"] = pd.to_numeric(df["AI Mood"], errors="coerce")
    df = df.dropna(subset=["AI Mood", "Paragraph"])
    return rs, df

rs, df = load_data()

st.sidebar.header("🔎 기간 설정")
my, xy = int(df["Year"].min()), int(df["Year"].max())
yr = st.sidebar.slider("연도", my, xy, (my, xy))
fdf = df[(df["Year"] >= yr[0]) & (df["Year"] <= yr[1])].copy()

c1, c2, c3, c4 = st.columns(4)
c1.metric("원본", f"{rs[0]:,}×{rs[1]}")
c2.metric("분석 기사", f"{len(fdf):,}건")
c3.metric("평균 점수", f"{fdf['AI Mood'].mean():.2f}/5")
c4.metric("긍정 비율", f"{(fdf['AI Mood']>=4).mean()*100:.1f}%")
st.markdown("---")

t1, t2, t3, t4 = st.tabs(["📈 추이", "⚖️ 기대vs우려", "🌍 사회문제", "🧠 감성예측"])

with t1:
    st.subheader(f"{yr[0]}~{yr[1]}년 기사 수 및 인식 변화")
    yc = fdf["Year"].value_counts().sort_index().reset_index()
    yc.columns = ["연도", "건수"]
    ym = fdf.groupby("Year")["AI Mood"].mean().reset_index()
    ym.columns = ["연도", "점수"]
    a, b = st.columns(2)
    a.plotly_chart(px.bar(yc, x="연도", y="건수", title="연도별 기사 수"), use_container_width=True)
    f2 = px.line(ym, x="연도", y="점수", markers=True, title="평균 인식 점수")
    f2.add_hline(y=3.0, line_dash="dash", line_color="gray")
    b.plotly_chart(f2, use_container_width=True)
    st.info("2010년대 이후 AI 기사가 급증했으며 평균 점수는 3.1~3.4점입니다.")

with t2:
    st.subheader("기대 vs 우려 요인 비교")
    nc = {"Controling AI (negative)":"통제 불능","Cyborg (negative)":"인간-기계","Ethics (negative)":"윤리 문제","Military (negative)":"군사·무기","Progress (negative)":"발전 부작용","Singularity (negative)":"특이점","Work (negative)":"일자리 감소"}
    pc = {"Cyborg (positive)":"신체 향상","Decisions (positive)":"의사결정","Education (positive)":"교육 혁신","Entertain (positive)":"오락","Healthcare (positive)":"의료·건강","Singularity (positive)":"초지능","Transportation (positive)":"자율주행","Work (positive)":"업무 효율"}
    nd = [{"요인":v,"횟수":int(pd.to_numeric(fdf[k],errors="coerce").sum())} for k,v in nc.items() if k in fdf.columns]
    pd_l = [{"요인":v,"횟수":int(pd.to_numeric(fdf[k],errors="coerce").sum())} for k,v in pc.items() if k in fdf.columns]
    a, b = st.columns(2)
    a.plotly_chart(px.bar(pd.DataFrame(nd).sort_values("횟수"), x="횟수", y="요인", orientation="h", title="⚠️ 우려", color_discrete_sequence=["#ef4444"]), use_container_width=True)
    b.plotly_chart(px.bar(pd.DataFrame(pd_l).sort_values("횟수"), x="횟수", y="요인", orientation="h", title="✨ 기대", color_discrete_sequence=["#10b981"]), use_container_width=True)

with t3:
    st.subheader("AI 시대의 핵심 사회 문제")
    st.markdown("### 🚨 1) 일자리 대체와 양극화")
    st.write("단순 업무와 전문직까지 대체 확산 → AI 리터러시·재교육 필요")
