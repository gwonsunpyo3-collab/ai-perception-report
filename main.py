with tab4:
    st.subheader("머신러닝 감성 예측 모델 & 핵심 단어")

    @st.cache_resource
    def train_model(data):
        temp = data.copy()
        temp["is_positive"] = (temp["AI Mood"] >= 4).astype(int)
        X_train, X_test, y_train, y_test = train_test_split(
            temp["Paragraph"].astype(str),
            temp["is_positive"],
            test_size=0.2,
            random_state=42,
            stratify=temp["is_positive"],
        )
        vec = TfidfVectorizer(max_features=3000, stop_words="english")
        X_train_v = vec.fit_transform(X_train)
        X_test_v = vec.transform(X_test)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(X_train_v, y_train)
        y_pred = clf.predict(X_test_v)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        return vec, clf, acc, cm

    vectorizer, model, acc, cm = train_model(df)
    st.success(f"✅ 테스트 데이터 예측 정확도: **{acc * 100:.2f}%**")

    c1, c2 = st.columns([1, 1.3])
    with c1:
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["부정/중립 예측", "긍정 예측"],
            y=["실제 부정/중립", "실제 긍정"],
            color_continuous_scale="Blues",
            title="혼동 행렬",
        )
        fig_cm.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_cm, use_container_width=True)

    with c2:
        feature_names = np.array(vectorizer.get_feature_names_out())
        coefs = model.coef_[0]
        top_pos_idx = np.argsort(coefs)[-10:]
        top_neg_idx = np.argsort(coefs)[:10]
        kw_df = pd.DataFrame({
            "단어": np.concatenate([feature_names[top_neg_idx], feature_names[top_pos_idx]]),
            "영향력 점수": np.concatenate([coefs[top_neg_idx], coefs[top_pos_idx]]),
            "구분": ["부정/우려"] * 10 + ["긍정/기대"] * 10,
        })
        fig_kw = px.bar(
            kw_df,
            x="영향력 점수",
            y="단어",
            color="구분",
            orientation="h",
            title="긍정 vs 부정 핵심 단어 Top 10",
            color_discrete_map={"부정/우려": "#ef4444", "긍정/기대": "#10b981"},
        )
        st.plotly_chart(fig_kw, use_container_width=True)

    st.markdown("---")
    st.markdown("#### ✍️ 직접 문장 넣어보기 (한국어·영어)")
    user_text = st.text_input(
        "AI에 관한 생각을 입력해 보세요:",
        "인공지능은 의료와 교육 분야를 발전시킬 것이다.",
    )
    if user_text:
        try:
            if any("\uac00" <= ch <= "\ud7a3" for ch in user_text):
                eng_text = GoogleTranslator(source="ko", target="en").translate(user_text)
                st.caption(f"🌐 번역된 문장: *{eng_text}*")
            else:
                eng_text = user_text
            vec_in = vectorizer.transform([eng_text])
            pred = model.predict(vec_in)[0]
            prob = model.predict_proba(vec_in)[0][pred] * 100
            if pred == 1:
                st.success(f"예측 결과: **긍정적 (기대)** — {prob:.1f}%")
            else:
                st.error(f"예측 결과: **부정/중립 (우려)** — {prob:.1f}%")
        except Exception:
            st.warning("번역 서버 오류입니다. 영어로 입력해 보세요.")
