import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from deep_translator import GoogleTranslator, MyMemoryTranslator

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

    nd = []
    for k, v in neg_map.items():
        if k in fdf.columns:
            s = int(pd.to_numeric(fdf[k], errors="coerce").sum())
            nd.append({"요인": v, "횟수": s})
    ndf = pd.DataFrame(nd).sort_values("횟수", ascending=True)

    pd_list = []
    for k, v in pos_map.items():
        if k in fdf.columns:
            s = int(pd.to_numeric(fdf[k], errors="coerce").sum())
            pd_list.append({"요인": v, "횟수": s})
    pdf = pd.DataFrame(pd_list).sort_values("횟수", ascending=True)

    cn, cp = st.columns(2)
    with cn:
        fn = px.bar(
            ndf, x="횟수", y="요인", orientation="h",
            title="주요 우려(부정) 요인",
            color_discrete_sequence=["#ef4444"],
        )
        st.plotly_chart(fn, use_container_width=True)

    with cp:
        fp = px.bar(
            pdf, x="횟수", y="요인", orientation="h",
            title="주요 기대(긍정) 요인",
            color_discrete_sequence=["#10b981"],
        )
        st.plotly_chart(fp, use_container_width=True)

    st.success(
        "일자리(Work)는 기대와 우려 양쪽에서 "
        "모두 상위권에 등장합니다."
    )

with tab3:
    st.subheader("AI 시대의 핵심 사회 문제와 해결 과제")

    st.markdown("### 1) 일자리 대체와 경제적 양극화 (Work)")
    st.write("- 현상: 단순 업무뿐 아니라 전문직도 AI가 대체")
    st.write("- 문제: 기술 활용 능력에 따른 소득 격차 심화")
    st.write("- 해결: AI 리터러시 교육 및 직무 재교육 확대")

    st.markdown("### 2) 알고리즘 편향성과 윤리 문제 (Ethics)")
    st.write("- 현상: 학습 데이터의 편견을 그대로 반영")
    st.write("- 문제: 딥페이크 범죄, 저작권 침해, 책임 불명확")
    st.write("- 해결: 데이터 검증 강화 및 AI 윤리 법안 마련")

    st.markdown("### 3) 군사·안보 위협과 통제권 (Military)")
    st.write("- 현상: 자율살상무기 및 사이버 공격 기술 발전")
    st.write("- 문제: 오작동·해킹 시 대규모 인명 피해 위험")
    st.write("- 해결: 국제 규제 협약 및 인간 중심 통제 원칙")

with tab4:
    st.subheader("머신러닝 감성 예측 모델 & 핵심 단어")

    @st.cache_resource
    def train_clf(data):
        tmp = data.copy()
        tmp["label"] = (tmp["AI Mood"] >= 4).astype(int)
        X_tr, X_te, y_tr, y_te = train_test_split(
            tmp["Paragraph"].astype(str),
            tmp["label"],
            test_size=0.2,
            random_state=42,
            stratify=tmp["label"],
        )
        vec = TfidfVectorizer(max_features=3000, stop_words="english")
        X_tr_v = vec.fit_transform(X_tr)
        X_te_v = vec.transform(X_te)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(X_tr_v, y_tr)
        pred = clf.predict(X_te_v)
        acc = accuracy_score(y_te, pred)
        cm = confusion_matrix(y_te, pred)
        return vec, clf, acc, cm

    vec, clf, acc, cm = train_clf(df)
    st.success(f"테스트 데이터 정확도: {acc * 100:.2f}%")

    c_l, c_r = st.columns([1, 1.3])
    with c_l:
        fcm = px.imshow(
            cm, text_auto=True,
            x=["부정/중립 예측", "긍정 예측"],
            y=["실제 부정/중립", "실제 긍정"],
            color_continuous_scale="Blues",
            title="혼동 행렬",
        )
        fcm.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fcm, use_container_width=True)

    with c_r:
        names = np.array(vec.get_feature_names_out())
        coefs = clf.coef_[0]
        p_idx = np.argsort(coefs)[-10:]
        n_idx = np.argsort(coefs)[:10]
        kdf = pd.DataFrame({
            "단어": np.concatenate([names[n_idx], names[p_idx]]),
            "점수": np.concatenate([coefs[n_idx], coefs[p_idx]]),
            "구분": ["부정"] * 10 + ["긍정"] * 10,
        })
        fkw = px.bar(
            kdf, x="점수", y="단어", color="구분", orientation="h",
            title="긍정 vs 부정 핵심 단어 Top 10",
            color_discrete_map={"부정": "#ef4444", "긍정": "#10b981"},
        )
        st.plotly_chart(fkw, use_container_width=True)

    st.markdown("---")
    st.markdown("#### 직접 문장 입력 (한국어·영어 모두 가능)")
    txt = st.text_input(
        "AI에 관한 생각을 입력해 보세요:",
        "인공지능은 의료와 교육 분야를 발전시킬 것이다.",
    )
    if txt:
        is_kor = any("\uac00" <= ch <= "\ud7a3" for ch in txt)
        eng = None

        if is_kor:
            try:
                eng = MyMemoryTranslator(
                    source="ko-KR", target="en-US"
                ).translate(txt)
                st.caption(f"번역된 문장: {eng}")
            except Exception:
                try:
                    eng = GoogleTranslator(
                        source="ko", target="en"
                    ).translate(txt)
                    st.caption(f"번역된 문장: {eng}")
                except Exception:
                    eng = None
        else:
            eng = txt

        if eng:
            xv = vec.transform([eng])
            y_out = clf.predict(xv)[0]
            prob = clf.predict_proba(xv)[0][y_out] * 100
            if y_out == 1:
                st.success(f"예측 결과: 긍정적 (기대) - {prob:.1f}%")
            else:
                st.error(f"예측 결과: 부정/중립 (우려) - {prob:.1f}%")
        else:
            pos_words = [
                "발전", "도움", "혁신", "편리", "기대",
                "향상", "효율", "성장", "치료", "좋", "긍정",
            ]
            neg_words = [
                "위험", "우려", "걱정", "실직", "대체",
                "범죄", "부작용", "편향", "무서", "나쁘", "부정",
            ]
            p_cnt = sum(1 for w in pos_words if w in txt)
            n_cnt = sum(1 for w in neg_words if w in txt)
            st.caption("번역 서버 연결이 지연되어 한국어 키워드 기준으로 분석했습니다.")
            if p_cnt > n_cnt:
                st.success("예측 결과: 긍정적 (기대)")
            else:
                st.error("예측 결과: 부정/중립 (우려)")
