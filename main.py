import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="AI 대중 인식 분석 보고서", layout="wide")
st.title("인공지능(AI)에 대한 대중의 인식 및 우려 변화 분석")
st.write("**학번: 20103** | 데이터 출처: Kaggle (Public Perception of AI)")

# 1. 데이터 불러오기 및 전처리
@st.cache_data
def load_and_clean_data():
    df = pd.read_csv('robot-ai-all-public.csv', encoding='latin1', low_memory=False)
    raw_shape = df.shape
    
    # 원래 27개 컬럼만 유지 (빈/밀림 열 49개 제거)
    df = df.iloc[:, :27]
    
    # 날짜 변환 및 오류/결측치 제거
    df['Article Date'] = pd.to_datetime(df['Article Date'], errors='coerce')
    df = df.dropna(subset=['Article Date'])
    
    # 시간순 오름차순 정렬
    df = df.sort_values(by='Article Date', ascending=True).reset_index(drop=True)
    df['Year'] = df['Article Date'].dt.year
    
    # AI Mood 숫자형 변환 및 결측치 제거
    df['AI Mood'] = pd.to_numeric(df['AI Mood'], errors='coerce')
    df = df.dropna(subset=['AI Mood', 'Paragraph'])
    return raw_shape, df

raw_shape, df = load_and_clean_data()

st.header("1. 데이터 살펴보기 & 전처리 결과")
col1, col2, col3 = st.columns(3)
col1.metric("원본 데이터 크기", f"{raw_shape[0]:,}행 × {raw_shape[1]}열")
col2.metric("전처리 후 크기", f"{df.shape[0]:,}행 × {df.shape[1]}열")
col3.metric("분석 기간", f"{df['Year'].min()}년 ~ {df['Year'].max()}년")

st.write("- 원본 데이터에서 날짜가 뒤섞여 있던 문제(1,443회 역행)와 날짜 결측·오류(7,596행), 불필요한 빈 열(49개)을 제거하고 연도순으로 재정렬했습니다.")
st.dataframe(df[['Article Date', 'Year', 'NYT section', 'AI Mood', 'Title']].head(10))

# 2. 연도별 데이터 건수 및 AI 인식(Mood) 시각화
st.header("2. 연도별 AI 기사 건수 및 평균 인식(AI Mood) 변화")
yearly_count = df['Year'].value_counts().sort_index()
yearly_mood = df.groupby('Year')['AI Mood'].mean()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(yearly_count.index, yearly_count.values, marker='o', color='#2563eb')
ax1.set_title("Number of AI Articles by Year")
ax1.set_xlabel("Year")
ax1.set_ylabel("Count")
ax1.grid(True, linestyle='--', alpha=0.5)

ax2.plot(yearly_mood.index, yearly_mood.values, marker='o', color='#dc2626')
ax2.set_title("Average AI Mood by Year (1~5)")
ax2.set_xlabel("Year")
ax2.set_ylabel("Average Mood")
ax2.grid(True, linestyle='--', alpha=0.5)

st.pyplot(fig)

# 3. 머신러닝 학습 및 평가 (긍정/부정 이진 분류)
st.header("3. 머신러닝 모델 학습 및 평가 (로지스틱 회귀)")
st.write("기사 본문(`Paragraph`) 텍스트를 학습시켜 해당 내용이 긍정적(4~5점)인지 부정/중립(1~3점)인지 예측합니다.")

df['is_positive'] = (df['AI Mood'] >= 4).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    df['Paragraph'].astype(str), df['is_positive'], test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer(max_features=3000, stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)
y_pred = model.predict(X_test_vec)
acc = accuracy_score(y_test, y_pred)

st.success(f"테스트 데이터(20%) 예측 정확도: **{acc * 100:.2f}%**")

st.subheader("직접 문장 넣어보기 (테스트)")
user_text = st.text_input("영어 문장을 입력해 보세요:", "AI will improve healthcare and education for everyone.")
if user_text:
    vec = vectorizer.transform([user_text])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0][pred] * 100
    label = "긍정적 (기대)" if pred == 1 else "부정/중립 (우려)"
    st.info(f"예측 결과: **{label}** ({prob:.1f}% 확신)")
