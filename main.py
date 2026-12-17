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
    df = pd.read_csv('robot-ai-all-public.csv', encoding='latin1', low_memory=False)
    raw_shape = df.shape
    df = df.iloc[:, :27]
    df['Article Date'] = pd.to_datetime(df['Article Date'], errors='coerce')
    df = df.dropna(subset=['Article Date'])
    df = df.sort_values(by='Article Date', ascending=True).reset_index(drop=True)
    df['Year'] = df['Article Date'].dt.year
    df['AI Mood'] = pd.to_numeric(df['AI Mood'], errors='coerce')
    df = df.dropna(subset=['AI Mood', 'Paragraph'])
    return raw_shape, df

raw_shape, df = load_and_clean_data()

# 사이드바 필터
st.sidebar.header("🔎 분석 기간 설정")
min_year, max_year = int(df['Year'].min()), int(df['Year'].max())
selected_years = st.sidebar.slider("연도 범위를 조절해 보세요", min_year, max_year, (min_year, max_year))
filtered_df = df[(df['Year'] >= selected_years[0]) & (df['Year'] <= selected_years[1])].copy()

st.sidebar.markdown("---")
st.sidebar.markdown(f"**선택 기간:** {selected_years[0]}년 ~ {selected_years[1]}년")
st.sidebar.markdown(f"**분석 기사 수:** {len(filtered_df):,}건")
st.sidebar.info("💡 그래프 위에 마우스를 올리면 정확한 수치를 볼 수 있습니다.")

# 상단 핵심 지표 (KPI 카드)
col1, col2, col3, col4 = st.columns(4)
col1.metric("원본 데이터 크기", f"{raw_shape[0]:,}행 × {raw_shape[1]}열")
col2.metric("분석 대상 기사 수", f"{len(filtered_df):,}건")
col3.metric("평균 AI 인식 점수", f"{filtered_df['AI Mood'].mean():.2f} / 5.0")
pos_ratio = (filtered_df['AI Mood'] >= 4).mean() * 100
col4.metric("긍정적 기사 비율 (4~5점)", f"{pos_ratio:.1f}%")

st.markdown("---")

# 4개 탭 구성
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 1. 연도별 추이 & 섹션 분석",
    "⚖️ 2. 기대 vs 우려 요인 비교",
    "🌍 3. AI가 가져온 사회 문제 심층 해설",
    "🧠 4. AI 감성 예측 모델 & 키워드"
])

# ==================== TAB 1: 연도별 추이 ====================
with tab1:
    st.subheader(f"1. {selected_years[0]}년 ~ {selected_years[1]}년 AI 기사 건수 및 대중 인식 변화")

    yearly_count = filtered_df['Year'].value_counts().sort_index().reset_index()
    yearly_count.columns = ['연도', '기사 건수']

    yearly_mood = filtered_df.groupby('Year')['AI Mood'].mean().reset_index()
    yearly_mood.columns = ['연도', '평균 인식 점수']

    c1, c2 = st.columns(2)
    with c1:
        fig_cnt = px.bar(
            yearly_count, x='연도', y='기사 건수',
            title='연도별 AI 관련 기사 건수',
            color_discrete_sequence=['#2563eb']
        )
        fig_cnt.update_layout(xaxis_title='연도', yaxis_title='기사 건수(건)')
        st.plotly_chart(fig_cnt, use_container_width=True)

    with c2:
        fig_mood = px.line(
            yearly_mood, x='연도', y='평균 인식 점수', markers=True,
            title='연도별 평균 AI 인식 점수 (1점: 매우 부정 ~ 5점: 매우 긍정)',
            color_discrete_sequence=['#dc2626']
        )
        fig_mood.add_hline(y=3.0, line_dash="dash", line_color="gray", annotation_text="중립 기준선 (3.0)")
        fig_mood.update_layout(xaxis_title='연도', yaxis_title='평균 인식 점수(점)')
        st.plotly_chart(fig_mood, use_container_width=True)

    st.info(
        "**📌 그래프 해석 (무엇을 알 수 있을까?)**\n\n"
        "* **기사 수의 폭발적 증가:** 1980~90년대에는 연 100건 내외였던 AI 기사가 2010년대 이후 급증하여 **2015년에는 900건 이상**을 기록했습니다. 이는 스마트폰, 빅데이터, 딥러닝 기술의 발전으로 AI가 현실의 산업·사회 문제로 다가왔음을 보여줍니다.\n"
        "* **인식 점수의 등락:** 평균 점수는 3.1~3.4점 사이로 **'약간 긍정적~중립'** 수준을 유지하지만, 기술 발전이 빠를수록 기대감과 동시에 우려(일자리 감소, 통제 불능 등)가 교차하며 점수가 출렁입니다."
    )

    st.markdown("#### 📰 어떤 분야(섹션)에서 AI를 가장 많이 다뤘을까?")
    section_map = {
        'Technology': '기술(Technology)',
        'Business': '경제·비즈니스(Business)',
        'Science': '과학(Science)',
        'Opinion': '오피니언·사설(Opinion)',
        'Arts': '문화·예술(Arts)',
        'U.S.': '미국 사회(U.S.)',
        'World': '국제(World)',
        'New York and Region': '지역 뉴스(NY & Region)',
        'Health': '건강·의료(Health)',
        'Sports': '스포츠(Sports)',
        'Movies': '영화(Movies)',
        'Books': '도서(Books)'
    }
    top_sec = filtered_df['NYT section'].value_counts().head(7).reset_index()
    top_sec.columns = ['섹션명', '기사 건수']
    top_sec['섹션명(한국어)'] = top_sec['섹션명'].map(lambda x: section_map.get(x, x))
    top_sec = top_sec.sort_values('기사 건수', ascending=True)

    fig_sec = px.bar(
        top_sec, x='기사 건수', y='섹션명(한국어)', orientation='h',
        title='AI를 가장 많이 언급한 상위 7개 뉴스 섹션',
        color_discrete_sequence=['#0d9488']
    )
    fig_sec.update_layout(xaxis_title='기사 건수(건)', yaxis_title='뉴스 섹션')
    st.plotly_chart(fig_sec, use_container_width=True)

# ==================== TAB 2: 기대 vs 우려 ====================
with tab2:
    st.subheader("2. 사람들은 AI의 어떤 점을 기대하고, 어떤 점을 두려워할까?")
    st.write("기사 본문에 기록된 긍정(기대) 요인과 부정(우려) 요인의 언급 횟수를 모두 집계해 비교했습니다.")

    neg_map = {
        'Controling AI (negative)': 'AI 통제 불능',
        'Cyborg (negative)': '인간-기계 융합(사이보그)',
        'Ethics (negative)': '윤리·도덕성 문제',
        'Military (negative)': '군사·무기화 위험',
        'Progress (negative)': '기술 발전 부작용',
        'Singularity (negative)': '특이점(인간 추월)',
        'Work (negative)': '일자리 감소·대체'
    }
    pos_map = {
        'Cyborg (positive)': '신체 능력 향상(사이보그)',
        'Decisions (positive)': '의사결정 지원',
        'Education (positive)': '교육 분야 혁신',
        'Entertain (positive)': '오락·엔터테인먼트',
        'Healthcare (positive)': '의료·건강 발전',
        'Singularity (positive)': '초지능을 통한 도약',
        'Transportation (positive)': '교통·자율주행 혁신',
        'Work (positive)': '업무 효율·생산성 향상'
    }

    neg_data = []
    for col, label in neg_map.items():
        if col in filtered_df.columns:
            neg_data.append({'요인': label, '언급 횟수': int(pd.to_numeric(filtered_df[col], errors='coerce').sum())})
    neg_df = pd.DataFrame(neg_data).sort_values('언급 횟수', ascending=True)

    pos_data = []
    for col, label in pos_map.items():
        if col in filtered_df.columns:
            pos_data.append({'요인': label, '언급 횟수': int(pd.to_numeric(filtered_df[col], errors='coerce').sum())})
    pos_df = pd.DataFrame(pos_data).sort_values('언급 횟수', ascending=True)

    col_n, col_p = st.columns(2)
    with col_n:
        fig_neg = px.bar(
            neg_df, x='언급 횟수', y='요인', orientation='h',
            title='⚠️ AI에 대한 주요 우려(부정) 요인',
            color_discrete_sequence=['#ef4444']
        )
        fig_neg.update_layout(xaxis_title='언급 횟수(회)', yaxis_title='')
        st.plotly_chart(fig_neg, use_container_width=True)

    with col_p:
        fig_pos = px.bar(
            pos_df, x='언급 횟수', y='요인', orientation='h',
            title='✨ AI에 대한 주요 기대(긍정) 요인',
            color_discrete_sequence=['#10b981']
        )
        fig_pos.update_layout(xaxis_title='언급 횟수(회)', yaxis_title='')
        st.plotly_chart(fig_pos, use_container_width=True)

    st.success(
        "**💡 핵심 인사이트: AI는 '양날의 검'**\n\n"
        "* **'일자리(Work)'**는 기대 요인과 우려 요인 양쪽 모두에서 상위권에 등장합니다. 사람들은 AI가 반복적인 업무를 대신해 **생산성을 높여줄 것**이라 기대하면서도, 동시에 **내 일자리를 빼앗을 것**이라 걱정하고 있습니다.\n"
        "* **기대 분야**에서는 의료·건강, 교통, 교육 등 삶의 질을 직접 높여주는 실용적인 영역이 두드러집니다.\n"
        "* **우려 분야**에서는 **통제 불능, 윤리 문제, 군사적 악용** 등 인간이 기술을 안전하게 관리할 수 있을지에 대한 근본적인 불안이 크게 나타납니다."
    )

# ==================== TAB 3: 사회 문제 심층 해설 ====================
with tab3:
    st.subheader("3. 데이터로 본 AI 시대의 핵심 사회 문제와 해결 과제")
    st.write("위 데이터에서 나타난 대중의 우려 요인들을 오늘날의 실제 사회 문제와 연결해 정리했습니다.")

    st.markdown("### 🚨 1) 일자리 대체와 경제적 양극화 (`Work` 이슈)")
    st.write(
        "* **현상:** 단순 제조·사무직을 넘어, 최근에는 번역·디자인·프로그래밍 같은 전문직 영역까지 생성형 AI가 빠르게 대체하고 있습니다.\n"
        "* **사회 문제:** AI 기술을 소유하고 활용할 줄 아는 계층과 그렇지 못한 계층 사이의 **소득 격차(디지털 양극화)**가 심화될 위험이 있습니다.\n"
        "* **해결 방향:** 단순 암기 위주의 교육에서 벗어나 **AI를 도구로 활용하는 리터러시 교육**, 직무 재교육 프로그램, 사회적 안전망(기본소득 논의 등)이 필요합니다."
    )

    st.markdown("### ⚖️ 2) 알고리즘 편향성과 윤리·저작권 문제 (`Ethics` 이슈)")
    st.write(
        "* **현상:** AI는 과거 데이터를 학습하기 때문에, 데이터에 담긴 인종·성별 편견을 그대로 따라 하는 **차별적 판단**(예: 채용 AI의 편향)을 내릴 수 있습니다.\n"
        "* **사회 문제:** 가짜 뉴스·딥페이크(Deepfake) 범죄, 창작자의 저작권 침해, AI가 잘못된 판단을 내렸을 때 **누가 법적 책임을 질 것인가**에 대한 기준이 부족합니다.\n"
        "* **해결 방향:** 데이터 검증 기준 강화, AI 생성물 워터마크 표시 의무화, 투명하고 공정한 **AI 윤리 법안(AI 기본법 등)** 마련이 중요합니다."
    )

    st.markdown("### 🛡️ 3) 군사·안보
