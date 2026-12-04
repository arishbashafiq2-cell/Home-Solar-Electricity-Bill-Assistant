import json
import joblib
import nltk
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.cluster import KMeans

st.set_page_config(
    page_title="SolarSense AI | Smart Energy Assistant",
    page_icon="☀️",
    layout="wide"
)

# --- CUSTOM PROFESSIONAL CSS ---
st.markdown("""
<style>
    .stApp {
        background-color: #f8fafc;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0284c7 100%);
        padding: 3.5rem 2.5rem;
        border-radius: 18px;
        color: white;
        text-align: center;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.18);
        margin-bottom: 2rem;
    }
    .hero-title {
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 0.6rem;
        letter-spacing: -0.5px;
    }
    .hero-sub {
        font-size: 1.15rem;
        color: #e0f2fe;
        max-width: 720px;
        margin: 0 auto 1.5rem auto;
        line-height: 1.6;
    }
    .feature-card {
        background: white;
        padding: 1.5rem;
        border-radius: 14px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.04);
        height: 100%;
    }
    .feature-card h4 {
        color: #0f172a;
        margin-bottom: 0.5rem;
        font-weight: 700;
    }
    .feature-card p {
        color: #475569;
        font-size: 0.95rem;
        line-height: 1.5;
    }
    .metric-banner {
        background: white;
        padding: 1rem 1.5rem;
        border-radius: 12px;
        border-left: 5px solid #f59e0b;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD DATA & MODELS ---
nltk.data.path.insert(0, "nltk_data")
try:
    analyser = SentimentIntensityAnalyzer()
except LookupError:
    nltk.download("vader_lexicon", quiet=True)
    analyser = SentimentIntensityAnalyzer()

@st.cache_resource
def load_assets():
    main_df = pd.read_csv("main.csv")
    fb_df = pd.read_csv("feedback.csv")
    with open("meta.json") as f:
        meta = json.load(f)
    with open("topic_keywords.json") as f:
        topics = json.load(f)

    try:
        sup_model = joblib.load("models/supervised.joblib")
        clu_model = joblib.load("models/clusters.joblib")
    except Exception:
        train = main_df[main_df["split"] == "train"]
        encode = make_column_transformer(
            (OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["season"]),
            remainder="passthrough"
        )
        sup_model = make_pipeline(encode, DecisionTreeRegressor(max_depth=5, random_state=42))
        sup_model.fit(train[["last_month_units", "solar_kw", "ac_hours", "season"]], train["next_month_units"])

        clu_model = make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=42))
        clu_model.fit(train[["last_month_units", "solar_kw", "ac_hours"]])

    img_model = tf.keras.models.load_model("models/images.keras")
    return sup_model, clu_model, img_model, main_df, fb_df, meta, topics

sup_model, clu_model, img_model, main_df, fb_df, meta, topic_rules = load_assets()

GROUP_NAMES = {
    0: "Group 0: High Usage & Small Solar (Needs Energy Audit)",
    1: "Group 1: Low Usage & Small Solar (Balanced Light User)",
    2: "Group 2: High Solar Capacity (Strong Solar Saver)"
}

def get_sentiment(text):
    if pd.isna(text) or not str(text).strip():
        return "empty"
    score = analyser.polarity_scores(str(text))["compound"]
    if score >= 0.05:
        return "positive"
    elif score <= -0.05:
        return "negative"
    return "neutral"

def get_topic(text):
    lower_text = str(text).lower()
    for topic, words in topic_rules.items():
        for w in words:
            if w in lower_text:
                return f"{topic} ({w})"
    return "other"

# --- PAGE NAVIGATION STATE ---
if "page" not in st.session_state:
    st.session_state["page"] = "home"

# ==========================================
# PAGE 1: PROFESSIONAL LANDING / MAIN PAGE
# ==========================================
if st.session_state["page"] == "home":
    st.markdown("""
    <div class="hero-box">
        <div class="hero-title">☀️ SolarSense AI</div>
        <div class="hero-sub">
            An intelligent home energy & solar management prototype. Estimate monthly electricity units, 
            discover household consumption profiles, inspect solar panel health via computer vision, 
            and analyze customer feedback in one unified dashboard.
        </div>
    </div>
    """, unsafe_allow_html=True)

    c_btn1, c_btn2, c_btn3 = st.columns([1.2, 1, 1.2])
    with c_btn2:
        if st.button("🚀 Launch Energy Dashboard", use_container_width=True, type="primary"):
            st.session_state["page"] = "dashboard"
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("Core AI Capabilities")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h4>📊 Bill & Unit Predictor</h4>
            <p>Uses a Decision Tree Regressor trained on seasonal usage, AC hours, and solar capacity to forecast next month's net electricity units.</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h4>🏘️ Usage Clustering</h4>
            <p>Groups households into three distinct energy profiles using KMeans clustering to identify high-load homes and solar savers.</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="feature-card">
            <h4>🔍 Panel Vision Check</h4>
            <p>A Convolutional Neural Network (CNN) inspects solar panel images to detect clean, dusty, or physically damaged panels.</p>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
        <div class="feature-card">
            <h4>💬 Feedback & Summary</h4>
            <p>Evaluates customer comments with offline NLTK VADER sentiment analysis and rule-based topic tagging for quick action.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class="metric-banner">
        <strong>Dataset & Model Overview:</strong> 1,000 Household Energy Records • 870 Solar Panel Images • 30 Labelled Customer Reviews • 100% Offline Ready
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# PAGE 2: 5-TAB INTERACTIVE AI DASHBOARD
# ==========================================
else:
    top_col1, top_col2 = st.columns([4, 1])
    with top_col1:
        st.title("☀️ SolarSense AI — Interactive Dashboard")
        st.caption("Educational Prototype | Demonstration Data & Offline Models")
    with top_col2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("⬅️ Back to Home", use_container_width=True):
            st.session_state["page"] = "home"
            st.rerun()

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. Bill & Units Prediction",
        "2. Usage Profiles",
        "3. Solar Panel Check",
        "4. Customer Comments",
        "5. Teaching & Energy Summary"
    ])

    with tab1:
        st.subheader("Next Month Net Units Estimator")
        col1, col2 = st.columns(2)
        with col1:
            last_units = st.number_input("Last Month Units", min_value=0, max_value=2000, value=450)
            solar_kw = st.selectbox("Solar System Size (kW)", [0, 3, 5, 10], index=2)
        with col2:
            ac_hours = st.slider("Daily AC Usage (Hours)", 0, 24, 6)
            season = st.radio("Season", ["summer", "winter"], horizontal=True)

                if st.button("Predict Next Month Units", type="primary"):
            inp = pd.DataFrame([{
                "last_month_units": last_units,
                "solar_kw": solar_kw,
                "ac_hours": ac_hours,
                "season": season
            }])
            pred_units = sup_model.predict(inp)[0]
            grp_id = clu_model.predict(inp[["last_month_units", "solar_kw", "ac_hours"]])[0]
            st.session_state["last_pred"] = round(float(pred_units), 1)
            st.session_state["last_group"] = GROUP_NAMES[grp_id]
            
            m1, m2 = st.columns(2)
            m1.metric("Estimated Next Month Usage", f"{pred_units:.1f} units")
            m2.info(f"**Assigned Profile:** {GROUP_NAMES[grp_id]}")

    with tab2:
        st.subheader("Household Usage Profiles (KMeans Clustering)")
        train_df = main_df[main_df["split"] == "train"].copy()
        train_df["Group"] = clu_model.predict(train_df[["last_month_units", "solar_kw", "ac_hours"]])
        summary_tbl = train_df.groupby("Group")[["last_month_units", "solar_kw", "ac_hours"]].mean().round(1)
        st.dataframe(summary_tbl, use_container_width=True)
        st.scatter_chart(train_df, x="last_month_units", y="next_month_units", color="Group")

    with tab3:
        st.subheader("Solar Panel Visual Condition Check (CNN)")
        c_img1, c_img2 = st.columns([1, 2])
        with c_img1:
            sample_choice = st.selectbox("Choose a sample panel image:", ["clean_panel.png", "dusty_panel.png", "damaged_panel.png"])
            uploaded = st.file_uploader("Or upload a panel image (PNG/JPG)", type=["png", "jpg", "jpeg"])
            img_source = uploaded if uploaded is not None else f"sample_images/{sample_choice}"
            img = Image.open(img_source).convert("RGB").resize((64, 64))
            st.image(img, caption="Processed 64x64 Input Image", width=180)
        with c_img2:
            arr = np.expand_dims(np.array(img), axis=0)
            probs = img_model.predict(arr, verbose=0)[0]
            classes = meta["image_classes"]
            pred_cls = classes[int(np.argmax(probs))]
            st.session_state["last_panel"] = pred_cls
            st.success(f"Model Suggestion: **{pred_cls}** (Confidence: {np.max(probs)*100:.1f}%)")
            st.selectbox("Human Confirmation (Override if needed):", classes, index=classes.index(pred_cls))

    with tab4:
        st.subheader("Customer Feedback Sentiment & Topic Rules")
        fb_df["Sentiment"] = fb_df["text"].apply(get_sentiment)
        fb_df["Topic"] = fb_df["text"].apply(get_topic)

        c1, c2 = st.columns(2)
        with c1:
            st.write("**Sentiment Counts**")
            st.bar_chart(fb_df["Sentiment"].value_counts())
        with c2:
            st.write("**Topic Counts**")
            st.bar_chart(fb_df["Topic"].apply(lambda x: x.split()[0]).value_counts())

        selected_comment = st.selectbox("Inspect a comment:", fb_df["text"].tolist())
        st.write("**Detected Sentiment:**", get_sentiment(selected_comment))
        st.write("**Detected Topic:**", get_topic(selected_comment))

    with tab5:
        st.subheader("Offline Summary & Recommendations")
        pred_val = st.session_state.get("last_pred", "Not calculated yet (Run Tab 1)")
        grp_val = st.session_state.get("last_group", "Not assigned yet (Run Tab 1)")
        panel_val = st.session_state.get("last_panel", "clean_panel")
        sent_counts = fb_df["text"].apply(get_sentiment).value_counts().to_dict()

        st.markdown(f"""
        <div class="feature-card">
            <h3>📋 Offline Teaching & Energy Summary</h3>
            <ul>
                <li><strong>Predicted Next Month Usage:</strong> {pred_val} units</li>
                <li><strong>Household Profile:</strong> {grp_val}</li>
                <li><strong>Latest Panel Check:</strong> {panel_val}</li>
                <li><strong>Feedback Overview:</strong> {sent_counts}</li>
            </ul>
            <p><em>Note: This is a fixed offline template based on demonstration models. Always verify panel condition physically before maintenance.</em></p>
        </div>
        """, unsafe_allow_html=True)

