

import streamlit as st
import pickle
import pandas as pd
import plotly.express as px

from pathlib import Path
from datetime import datetime

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Fake News Detection AI",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- PROFESSIONAL CSS ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0b1020, #151b35);
    color: white;
}

.block-container {
    padding-top: 2rem;
    max-width: 1250px;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: white;
}

.subtitle {
    color: #aab7d5;
    font-size: 16px;
}

.info-card {
    background: linear-gradient(135deg, #202d50, #303c67);
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #46557e;
    min-height: 115px;
}

.info-label {
    color: #b9c6e5;
    font-size: 14px;
}

.info-value {
    color: white;
    font-size: 24px;
    font-weight: bold;
}

.result-box {
    padding: 22px;
    border-radius: 14px;
    text-align: center;
    font-size: 23px;
    font-weight: bold;
}

.real {
    background: #123e37;
    color: #65e6b5;
}

.fake {
    background: #49232e;
    color: #ff8295;
}

.section-title {
    font-size: 25px;
    font-weight: 700;
    color: white;
}

div.stButton > button {
    background: linear-gradient(90deg, #6558e8, #9175ff);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
    font-weight: bold;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD ML MODEL ----------------
@st.cache_resource
def load_model():

    model_path = Path(__file__).parent / "fake_news_model.pkl"

    with open(model_path, "rb") as file:
        model, vectorizer = pickle.load(file)

    return model, vectorizer


try:
    model, vectorizer = load_model()

except Exception as e:
    st.error("Model not found. Please run train.py first.")
    st.code(str(e))
    st.stop()


# ---------------- SESSION DATA ----------------
if "history" not in st.session_state:
    st.session_state.history = []


# ---------------- SIDEBAR ----------------
with st.sidebar:

    st.title("📰 News AI")
    st.caption("Fake News Detection System")

    st.divider()

    st.subheader("Navigation")

    page = st.radio(
        "Select Section",
        [
            "Dashboard",
            "Prediction History",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("### Technologies")
    st.write("🐍 Python")
    st.write("🤖 Machine Learning")
    st.write("📊 Scikit-learn")
    st.write("🌐 Streamlit")
    st.write("📈 Plotly")

    st.divider()

    st.caption("AI & DS Project | 2026")


# ---------------- CALCULATE STATISTICS ----------------
total_news = len(st.session_state.history)

real_count = sum(
    1 for item in st.session_state.history
    if item["Prediction"] == "Real News"
)

fake_count = sum(
    1 for item in st.session_state.history
    if item["Prediction"] == "Fake News"
)


# ---------------- DASHBOARD ----------------
if page == "Dashboard":

    # HEADER
    header1, header2 = st.columns([1.5, 1])

    with header1:

        st.markdown(
            '<div class="main-title">'
            '📰 Fake News Detection System'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="subtitle">'
            'AI & Machine Learning Based News Classification'
            '</div>',
            unsafe_allow_html=True
        )

    with header2:

        st.image(
            "https://images.unsplash.com/photo-1504711434969-e33886168f5c?w=900",
            use_container_width=True
        )

    st.divider()

    # PROJECT INFORMATION CARDS
    st.subheader("Project Overview")

    c1, c2, c3 = st.columns(3)

    cards = [
        (c1, "MODEL", "Logistic Regression"),
        (c2, "TECHNOLOGY", "Python + ML"),
        (c3, "TASK", "Text Classification")
    ]

    for col, label, value in cards:

        with col:

            st.markdown(f"""
            <div class="info-card">
                <div class="info-label">{label}</div>
                <div class="info-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.write("")

    # NEWS STATISTICS
    st.markdown(
        '<div class="section-title">📊 News Statistics</div>',
        unsafe_allow_html=True
    )

    m1, m2, m3 = st.columns(3)

    m1.metric("Total News Checked", total_news)
    m2.metric("Real News", real_count)
    m3.metric("Fake News", fake_count)

    # PIE CHART
    if total_news > 0:

        chart_data = pd.DataFrame({
            "News Type": ["Real News", "Fake News"],
            "Count": [real_count, fake_count]
        })

        fig = px.pie(
            chart_data,
            names="News Type",
            values="Count",
            title="Real vs Fake News Distribution",
            hole=0.45,
            color="News Type",
            color_discrete_map={
                "Real News": "#27c99a",
                "Fake News": "#ff647c"
            }
        )

        fig.update_layout(
            paper_bgcolor="#151b35",
            plot_bgcolor="#151b35",
            font_color="white"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:

        st.info(
            "Check some news articles to display statistics and chart."
        )

    st.divider()

    # NEWS PREDICTION
    st.markdown(
        '<div class="section-title">🔍 News Prediction</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter a news article below to check its prediction."
    )

    news = st.text_area(
        "Enter News Article",
        height=180,
        placeholder="Paste your complete news article here..."
    )

    col1, col2 = st.columns(2)

    with col1:

        predict_button = st.button(
            "🔎 Predict News",
            use_container_width=True
        )

    with col2:

        reset_button = st.button(
            "🔄 Clear Input",
            use_container_width=True
        )

    if reset_button:
        st.rerun()

    if predict_button:

        if not news.strip():

            st.warning("Please enter a news article first.")

        else:

            try:

                news_vector = vectorizer.transform([news])

                prediction = model.predict(news_vector)[0]

                confidence = None

                if hasattr(model, "predict_proba"):

                    probabilities = model.predict_proba(
                        news_vector
                    )[0]

                    class_index = list(model.classes_).index(
                        prediction
                    )

                    confidence = probabilities[class_index] * 100

                if int(prediction) == 1:

                    result = "Real News"

                    st.markdown("""
                    <div class="result-box real">
                        ✅ REAL NEWS DETECTED
                    </div>
                    """, unsafe_allow_html=True)

                else:

                    result = "Fake News"

                    st.markdown("""
                    <div class="result-box fake">
                        ❌ FAKE NEWS DETECTED
                    </div>
                    """, unsafe_allow_html=True)

                if confidence is not None:

                    st.write("")
                    st.subheader("Prediction Confidence")

                    st.progress(int(confidence))

                    st.metric(
                        "Model Confidence",
                        f"{confidence:.2f}%"
                    )

                # SAVE HISTORY
                st.session_state.history.insert(0, {
                    "News": news[:100],
                    "Prediction": result,
                    "Confidence": (
                        f"{confidence:.2f}%"
                        if confidence is not None
                        else "N/A"
                    ),
                    "Time": datetime.now().strftime(
                        "%d-%m-%Y %H:%M:%S"
                    )
                })

                st.caption(
                    "Note: This is an ML-based prediction, "
                    "not a guarantee of news authenticity."
                )

            except Exception as e:

                st.error("Prediction failed.")
                st.code(str(e))


# ---------------- PREDICTION HISTORY ----------------
elif page == "Prediction History":

    st.title("📊 Prediction History")

    st.write("Previously checked news articles.")

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Download History CSV",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("🗑️ Clear History"):

            st.session_state.history = []
            st.rerun()

    else:

        st.info("No prediction history available yet.")


# ---------------- ABOUT PROJECT ----------------
elif page == "About Project":

    st.title("ℹ️ About Fake News Detection")

    st.write("""
    Fake News Detection is an Artificial Intelligence and
    Machine Learning based project.

    It identifies whether a given news article is likely
    to be Real or Fake using text classification.

    ### Machine Learning Algorithm
    - Logistic Regression

    ### Text Processing
    - TF-IDF Vectorization

    ### Programming Language
    - Python

    ### Libraries
    - Pandas
    - NumPy
    - Scikit-learn
    - Streamlit
    - Plotly

    ### Main Features
    - News Classification
    - Real and Fake News Prediction
    - Prediction Confidence
    - Prediction History
    - News Statistics Dashboard
    - Download Prediction History
    """)

    st.info(
        "The system classifies news using patterns learned "
        "from its training dataset. It does not independently "
        "verify news from trusted sources."
    )


# ---------------- FOOTER ----------------
st.divider()

st.markdown(
    "<center style='color:#9ba9c9;'>"
    "Fake News Detection System | AI & DS Project"
    "<br>Developed using Python and Machine Learning"
    "</center>",
    unsafe_allow_html=True
)
