import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import time

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Emotion Vision",
    page_icon="🧠",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
model = load_model("emotion_model.keras")

emotion_labels = [
    "😠 Angry",
    "🤢 Disgust",
    "😨 Fear",
    "😄 Happy",
    "😐 Neutral",
    "😢 Sad",
    "😲 Surprise"
]

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

.main {
    background: linear-gradient(135deg, #0f172a, #020617);
    color: white;
}

.block-container {
    padding-top: 2rem;
}

.title {
    text-align: center;
    font-size: 70px;
    font-weight: 900;
    background: linear-gradient(to right, #38bdf8, #818cf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: glow 2s ease-in-out infinite alternate;
}

.subtitle {
    text-align: center;
    color: #cbd5e1;
    font-size: 20px;
    margin-bottom: 40px;
}

@keyframes glow {
    from {
        filter: drop-shadow(0 0 10px #38bdf8);
    }
    to {
        filter: drop-shadow(0 0 25px #818cf8);
    }
}

.upload-box {
    border: 2px dashed #38bdf8;
    border-radius: 20px;
    padding: 25px;
    background-color: rgba(255,255,255,0.03);
}

.result-card {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    padding: 30px;
    border-radius: 25px;
    text-align: center;
    box-shadow: 0px 0px 25px rgba(56,189,248,0.3);
}

.prediction {
    font-size: 42px;
    font-weight: bold;
    color: #38bdf8;
}

.confidence {
    font-size: 20px;
    color: #cbd5e1;
}

.metric-box {
    background: rgba(255,255,255,0.05);
    padding: 20px;
    border-radius: 20px;
    text-align: center;
}

.stButton>button {
    width: 100%;
    background: linear-gradient(to right, #38bdf8, #6366f1);
    color: white;
    font-size: 20px;
    border-radius: 15px;
    height: 3.2em;
    border: none;
    transition: 0.3s;
}

.stButton>button:hover {
    transform: scale(1.03);
    box-shadow: 0px 0px 20px rgba(56,189,248,0.6);
}

</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown(
    '<div class="title">🧠 AI Emotion Vision</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Advanced Emotion Detection using Deep Learning CNN</div>',
    unsafe_allow_html=True
)

# ---------------- TOP METRICS ----------------
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-box">
        <h2>🎯 Accuracy</h2>
        <h1>65%</h1>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-box">
        <h2>🧠 Model</h2>
        <h1>CNN</h1>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-box">
        <h2>📸 Classes</h2>
        <h1>7</h1>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# ---------------- MAIN SECTION ----------------
left_col, right_col = st.columns([1,1])

with left_col:

    st.markdown('<div class="upload-box">', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "📤 Upload Face Image",
        type=["jpg", "jpeg", "png"]
    )

    st.markdown('</div>', unsafe_allow_html=True)

    if uploaded_file is not None:

        img = Image.open(uploaded_file).convert("L")

        st.image(img, caption="Uploaded Face", width=350)

with right_col:

    if uploaded_file is not None:

        with st.spinner("🧠 AI analyzing emotion..."):

            time.sleep(2)

            # preprocessing
            img = img.resize((48,48))

            img_array = image.img_to_array(img)

            img_array = img_array / 255.0

            img_array = np.expand_dims(img_array, axis=0)

            # prediction
            prediction = model.predict(img_array)

            predicted_class = np.argmax(prediction)

            confidence = np.max(prediction) * 100

            emotion = emotion_labels[predicted_class]

            st.markdown(f"""
            <div class="result-card">
                <h1>Prediction Result</h1>
                <div class="prediction">{emotion}</div>
                <br>
                <div class="confidence">
                    Confidence Score: {confidence:.2f}%
                </div>
            </div>
            """, unsafe_allow_html=True)

# ---------------- FOOTER ----------------
st.write("")
st.write("")

st.markdown("""
<div style='text-align:center; color:gray;'>
Built with ❤️ using TensorFlow, CNN & Streamlit
</div>
""", unsafe_allow_html=True)