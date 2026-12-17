import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# 페이지 설정
st.set_page_config(page_title="AI 대중 인식 심층 분석 리포트", layout="wide")

# 상단 타이틀
st.title("🤖 인공지능(AI)에 대한 대중의 인식 및 우려 변화 분석")
st.caption("학번: 20103 | 데이터 출처: Kaggle (Public Perception of AI - NYT 기사 기반)")

# 1. 데이터 불러오기 및 전처리
@st.cache_data
def load_and_clean_data():
    df = pd.read_csv('robot-ai-all-public.csv', encoding='latin1', low_memory=False)
    raw_shape = df.shape
    
    # 원래 27개 컬럼만 유지
    df = df.iloc[:, :27]
    
    # 날짜 변환 및 오류/결측치 제거 + 시간순 정렬
    df['Article Date'] = pd.to_datetime(df['Article Date'], errors='coerce')
    df = df.dropna(subset=['Article Date'])
    df = df.sort_values(by='Article Date', ascending=True).reset_index(drop=True)
    df['Year'] = df['Article Date'].dt.year
    
    # AI Mood 숫자형 변환 및 결측치 제거
    df['AI Mood'] = pd.to_numeric(df['AI Mood'], errors='coerce')
    df = df.dropna(subset=['AI Mood', 'Paragraph'])
    return raw_shape, df

raw_shape, df = load_and_clean_data()

# 사이드바 필터 (인터랙티브 요소)
st.sidebar.header("🔎 분석 기간 필터")
min_year, max_year = int(df['Year'].min()), int(df['Year'].max())
selected_years = st.sidebar.slider("연도 범위를 선택하세요", min_year, max_year, (min_year, max_year))
filtered_df = df[(df['Year'] >= selected_years[0]) & (df['Year'] <= selected_years[1])].copy()

st.sidebar.markdown("---")
st.sidebar.markdown(f"**선택된 기간:** {selected_years[0]}년 ~ {selected_years[1]}년")
st.sidebar.markdown(f"**분석 기사 수:** {len(filtered_df):,}건")

# 상단 핵심 요약 카드 (KPI)
col1, col2, col3, col4 = st.columns(4)
col1.metric("원본 데이터 크기", f"{raw_shape[0]:,}행 × {raw_shape[1]}열")
col2.metric("분석 대상 (필터 적용)", f"{len(filtered_df):,}건")
col3.metric("평균 AI 인식 점수", f"{filtered_df['AI Mood'].mean():.2f} / 5.0")
pos_ratio = (filtered_df['AI Mood'] >= 4).mean() * 100
col4.metric("긍정적 기사 비율 (4~5점)", f"{pos_ratio:.1f}%")

st.markdown("---")

# 3개 탭으로 깔끔하게 분리
tab1, tab2, tab3 = st.tabs([
    "📈 1. 연도별 추이 & 섹션 분석",
    "⚖️ 2. 기대 vs 우려 요인 비교",
    "🧠 3. AI 감성 예측 모델 & 키워드"
])

# ==================== TAB 1 ====================
with tab1:
    st.subheader(f"{selected_years[0]}년 ~ {selected_years[1]}년 AI 기사 건수 및 인식(Mood) 변화")
    
    yearly_count = filtered_df['Year'].value_counts().sort_index()
    yearly_mood = filtered_df.groupby('Year')['AI Mood'].mean()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    ax1.bar(yearly_count.index, yearly_count.values, color='#2563eb', alpha=0.8)
    ax1.set_title("Number of AI Articles by Year", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Articles")
    ax1.grid(axis='y', linestyle='--', alpha=0.4)
    
    ax2.plot(yearly_mood.index, yearly_mood.values, marker='o', color='#dc2626', linewidth=2)
    ax2.axhline(3.0, color='gray', linestyle='--', linewidth=1, label='Neutral (3.0)')
    ax2.set_title("Average AI Mood by Year (1=Negative, 5=Positive)", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Average Mood")
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.4)
    st.pyplot(fig)
    
    st.markdown("#### 💡 데이터 전처리 & 섹션별 요약")
    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        st.info("원본 데이터에서 날짜가 뒤섞인 문제(1,443회 역행), 날짜 결측·오류(7,596행), 불필요한 빈 열(49개)을 제거하고 시간순으로 재정렬했습니다.")
        st.dataframe(filtered_df[['Article Date', 'Year', 'NYT section', 'AI Mood', 'Title']].head(8), use_container_width=True)
    with col_b:
        top_sections = filtered_df['NYT section'].value_counts().head(7).sort_values()
        fig_sec, ax_sec = plt.subplots(figsize=(6, 3.8))
        ax_sec.barh(top_sections.index, top_sections.values, color='#0d9488')
        ax_sec.set_title("Top 7 NYT Sections Mentioning AI", fontweight='bold')
        ax_sec.set_xlabel("Article Count")
        st.pyplot(fig_sec)

# ==================== TAB 2 ====================
with tab2:
    st.subheader("사람들은 AI의 어떤 점을 기대하고, 어떤 점을 우려할까?")
    st.write("기사 본문에 태깅된 긍정/부정 세부 요인들을 합산해 비교한 결과입니다.")
    
    neg_cols = [
        'Controling AI (negative)', 'Cyborg (negative)', 'Ethics (negative)',
        'Military (negative)', 'Progress (negative)', 'Singularity (negative)', 'Work (negative)'
    ]
    pos_cols = [
        'Cyborg (positive)', 'Decisions (positive)', 'Education (positive)',
        'Entertain (positive)', 'Healthcare (positive)', 'Singularity (positive)',
        'Transportation (positive)', 'Work (positive)'
    ]
    
    neg_sums = {}
    for c in neg_cols:
        if c in filtered_df.columns:
            neg_sums[c.replace(' (negative)', '')] = pd.to_numeric(filtered_df[c], errors='coerce').sum()
            
    pos_sums = {}
    for c in pos_cols:
        if c in filtered_df.columns:
            pos_sums[c.replace(' (positive)', '')] = pd.to_numeric(filtered_df[c], errors='coerce').sum()
    
    fig_comp, (ax_neg, ax_pos) = plt.subplots(1, 2, figsize=(13, 5))
    
    neg_s = pd.Series(neg_sums).sort_values()
    ax_neg.barh(neg_s.index, neg_s.values, color='#ef4444')
    ax_neg.set_title("Negative Concerns (우려 요인)", fontsize=12, fontweight='bold')
    ax_neg.set_xlabel("Mentions")
    
    pos_s = pd.Series(pos_sums).sort_values()
    ax_pos.barh(pos_s.index, pos_s.values, color='#10b981')
    ax_pos.set_title("Positive Expectations (기대 요인)", fontsize=12, fontweight='bold')
    ax_pos.set_xlabel("Mentions")
    
    plt.tight_layout()
    st.pyplot(fig_comp)

# ==================== TAB 3 ====================
with tab3:
    st.subheader("머신러닝 모델 학습 및 평가 (클래스 불균형 보정)")
    st.write("기존 모델은 중립·부정 데이터가 더 많아 무조건 부정으로 치우치는 문제가 있었습니다. 이를 해결하기 위해 `class_weight='balanced'` 옵션을 적용했습니다.")
    
    @st.cache_resource
    def train_model(data):
        temp = data.copy()
        temp['is_positive'] = (temp['AI Mood'] >= 4).astype(int)
        X_train, X_test, y_train, y_test = train_test_split(
            temp['Paragraph'].astype(str), temp['is_positive'], test_size=0.2, random_state=42, stratify=temp['is_positive']
        )
        vec = TfidfVectorizer(max_features=3000, stop_words='english')
        X_train_v = vec.fit_transform(X_train)
        X_test_v = vec.transform(X_test)
        
        clf = LogisticRegression(max_iter=1000, class_weight='balanced')
        clf.fit(X_train_v, y_train)
        y_pred = clf.predict(X_test_v)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        return vec, clf, acc, cm

    vectorizer, model, acc, cm = train_model(df)
    
    st.success(f"테스트 데이터(20%) 예측 정확도: **{acc * 100:.2f}%** (전체 데이터 1986~2016 기준)")
    
    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.markdown("#### 혼동 행렬 (Confusion Matrix)")
        fig_cm, ax_cm = plt.subplots(figsize=(4.5, 4))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Neg/Neu', 'Positive'])
        disp.plot(ax=ax_cm, cmap='Blues', colorbar=False)
        st.pyplot(fig_cm)
        
    with c2:
        st.markdown("#### 모델이 뽑은 핵심 영향 단어 (Top 10)")
        feature_names = np.array(vectorizer.get_feature_names_out())
        coefs = model.coef_[0]
        top_pos_idx = np.argsort(coefs)[-10:]
        top_neg_idx = np.argsort(coefs)[:10]
        
        fig_kw, (ax_kneg, ax_kpos) = plt.subplots(1, 2, figsize=(8, 4))
        ax_kneg.barh(feature_names[top_neg_idx], coefs[top_neg_idx], color='#ef4444')
        ax_kneg.set_title("Negative Words")
        ax_kpos.barh(feature_names[top_pos_idx], coefs[top_pos_idx], color='#10b981')
        ax_kpos.set_title("Positive Words")
        plt.tight_layout()
        st.pyplot(fig_kw)

    st.markdown("---")
    st.markdown("#### ✍️ 직접 영어 문장 넣어보기 (실시간 감성 예측)")
    user_text = st.text_input("AI에 관한 영어 문장을 입력해 보세요:", "AI will improve healthcare and education for everyone.")
    if user_text:
        vec_in = vectorizer.transform([user_text])
        pred = model.predict(vec_in)[0]
        prob = model.predict_proba(vec_in)[0][pred] * 100
        if pred == 1:
            st.success(f"예측 결과: **긍정적 (기대)** — {prob:.1f}% 확신")
        else:
            st.error(f"예측 결과: **부정/중립 (우려)** — {prob:.1f}% 확신")
