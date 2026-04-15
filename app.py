import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image, ImageOps, ImageFilter
import joblib
import os
from sklearn.datasets import fetch_openml
from streamlit_drawable_canvas import st_canvas

# --- CONFIGURATION & STYLING ---
st.set_page_config(
    page_title="Neural MNIST Pro | Premium Edition",
    page_icon="🧠",
    layout="wide"
)

# --- THEME MANAGEMENT ---
if 'theme' not in st.session_state:
    st.session_state.theme = 'Dark'

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2103/2103633.png", width=80)
    st.title("System Settings")
    theme_mode = st.toggle("🌙 Dark Mode", value=True if st.session_state.theme == 'Dark' else False)
    st.session_state.theme = 'Dark' if theme_mode else 'Light'
    
    st.markdown("---")
    # Model Download Section
    st.subheader("📦 Model Export")
    if os.path.exists('mnist_model.joblib'):
        with open('mnist_model.joblib', 'rb') as f:
            st.download_button("Download .joblib Model", f, file_name="mnist_ann_model.joblib")
    st.markdown("---")

# CSS Variables based on Mode
if st.session_state.theme == 'Dark':
    bg_gradient = "radial-gradient(circle at top left, #1a1c2c 0%, #0c0d12 100%)"
    card_bg = "rgba(255, 255, 255, 0.03)"
    text_color = "#e0e6ed"
    subtext_color = "#94a3b8"
    border_color = "rgba(255, 255, 255, 0.1)"
    plotly_font = "#94a3b8"
    canvas_bg = "#000000"
    canvas_stroke = "#FFFFFF"
else:
    bg_gradient = "linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%)"
    card_bg = "rgba(255, 255, 255, 0.7)"
    text_color = "#1e293b"
    subtext_color = "#475569"
    border_color = "rgba(0, 0, 0, 0.05)"
    plotly_font = "#475569"
    canvas_bg = "#ffffff"
    canvas_stroke = "#000000"

st.markdown(f"""
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap" rel="stylesheet">
<style>
    body {{ font-family: 'Outfit', sans-serif; background-color: {bg_gradient}; color: {text_color}; }}
    .stApp {{ background: {bg_gradient}; }}
    .header-text {{ background: linear-gradient(90deg, #6366f1, #a855f7, #ec4899); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 800; font-size: 3.5rem; margin-bottom: 0.5rem; }}
    .glass-card {{ background: {card_bg}; backdrop-filter: blur(12px); border: 1px solid {border_color}; border-radius: 20px; padding: 2rem; box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.1); margin-bottom: 2rem; color: {text_color} !important; }}
    .glass-card h1, .glass-card h2, .glass-card h3, .glass-card p {{ color: {text_color} !important; }}
    .stat-box {{ text-align: center; padding: 1rem; border-radius: 12px; background: rgba(99, 102, 241, 0.1); border: 1px solid rgba(99, 102, 241, 0.2); }}
    .stat-label {{ font-size: 0.9rem; color: {subtext_color}; }}
    .stat-value {{ font-size: 1.8rem; font-weight: 700; color: {text_color}; }}
    #MainMenu {{visibility: hidden;}} footer {{visibility: hidden;}}
</style>
""", unsafe_allow_html=True)

# --- UTILS ---
@st.cache_resource
def load_nn_model():
    return joblib.load('mnist_model.joblib') if os.path.exists('mnist_model.joblib') else None

@st.cache_data
def get_mnist_samples():
    X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)
    return X[:25], y[:25]

def preprocess_digit(image):
    if image.mode != 'L': image = image.convert('L')
    image_np = np.array(image)
    if np.mean(image_np) > 127: image = ImageOps.invert(image)
    bbox = image.getbbox()
    if bbox: image = image.crop(bbox)
    width, height = image.size
    max_dim = max(width, height)
    ratio = 20.0 / max_dim
    new_size = (int(width * ratio), int(height * ratio))
    image = image.resize(new_size, Image.Resampling.LANCZOS)
    final_canvas = Image.new('L', (28, 28), 0)
    final_canvas.paste(image, ((28 - new_size[0]) // 2, (28 - new_size[1]) // 2))
    img_array = np.array(final_canvas).astype('float32') / 255.0
    return img_array.reshape(1, 784), final_canvas

# --- APP ---
st.markdown('<h1 class="header-text">Neural MNIST Pro</h1>', unsafe_allow_html=True)
st.markdown(f'<p style="color: {subtext_color}; font-size: 1.2rem; margin-bottom: 2rem;">Real-time Neural Intelligence Dashboard</p>', unsafe_allow_html=True)

model = load_nn_model()
metrics = joblib.load('metrics.pkl') if os.path.exists('metrics.pkl') else None
history = joblib.load('training_history.pkl') if os.path.exists('training_history.pkl') else None

tab_predict, tab_analytics, tab_samples = st.tabs(["🚀 Prediction Lab", "📈 Analytics", "🔎 Data Explorer"])

with tab_predict:
    col_input, col_output = st.columns([1, 1.2])
    
    with col_input:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("Input Method")
        input_type = st.radio("Choose Input:", ["✍️ Draw Digit", "📁 Upload Image"], horizontal=True)
        
        input_img = None
        if input_type == "✍️ Draw Digit":
            st.write("Draw a digit in the box below:")
            canvas_result = st_canvas(
                fill_color="rgba(255, 255, 255, 0.)",
                stroke_width=20,
                stroke_color=canvas_stroke,
                background_color=canvas_bg,
                height=300, width=300,
                drawing_mode="freedraw",
                key="canvas",
            )
            if canvas_result.image_data is not None:
                # Convert to PIL and handle alpha channel
                input_img = Image.fromarray(canvas_result.image_data.astype('uint8'), 'RGBA')
        else:
            uploaded_file = st.file_uploader("Upload digit...", type=["jpg", "png", "jpeg"], label_visibility="collapsed")
            if uploaded_file:
                input_img = Image.open(uploaded_file)
        
        if input_img:
            processed_input, vision_img = preprocess_digit(input_img)
            st.markdown("---")
            st.subheader("Neuro-Vision")
            st.image(vision_img, caption="Model Input (28x28)", width=120)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_output:
        if input_img and model:
            with st.spinner("Processing..."):
                probs = model.predict_proba(processed_input)[0]
                pred = np.argmax(probs)
                conf = np.max(probs) * 100
                st.markdown(f'''
                <div class="glass-card" style="text-align: center; border-left: 5px solid #6366f1;">
                     <h1 style="font-size: 6rem; margin: 0;">{pred}</h1>
                    <p style="font-size: 1.5rem; color: #10b981; font-weight: 600;">{conf:.1f}% Match</p>
                </div>
                ''', unsafe_allow_html=True)
                
                fig = go.Figure(go.Bar(x=list(range(10)), y=probs, marker_color=['#6366f1' if i == pred else '#cbd5e1' for i in range(10)]))
                fig.update_layout(title="Predictions", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color=plotly_font), height=250, margin=dict(t=30, b=0))
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown(f'<div class="glass-card" style="height: 400px; display: flex; align-items: center; justify-content: center; opacity: 0.5;">Interaction detected...</div>', unsafe_allow_html=True)

with tab_analytics:
    if metrics:
        cols = st.columns(4)
        for col, (l, v) in zip(cols, [("Accuracy", metrics["accuracy"]), ("Precision", metrics["precision"]), ("Recall", metrics["recall"]), ("F1", metrics["f1"])]):
            with col: st.markdown(f'<div class="stat-box"><div class="stat-label">{l}</div><div class="stat-value">{v:.1%}</div></div>', unsafe_allow_html=True)
        col_c1, col_c2 = st.columns([1.2, 1])
        with col_c1:
             fig_l = px.line(y=history['loss'], labels={'y': 'Loss', 'x': 'Epochs'}, color_discrete_sequence=['#a855f7'])
             fig_l.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color=plotly_font))
             st.plotly_chart(fig_l, use_container_width=True)
        with col_c2:
             fig_cm = px.imshow(metrics['confusion_matrix'], text_auto=True, color_continuous_scale='Purples')
             fig_cm.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color=plotly_font))
             st.plotly_chart(fig_cm, use_container_width=True)

with tab_samples:
    samples_x, samples_y = get_mnist_samples()
    for r in range(5):
        cols = st.columns(5)
        for c in range(5):
            idx = r*5+c
            cols[c].image(samples_x[idx].reshape(28, 28), caption=f"Digit {samples_y[idx]}", use_container_width=True)

st.markdown(f'<p style="text-align: center; color: {subtext_color}; font-size: 0.8rem; margin-top: 5rem;">Neural MNIST Pro | Built with Antigravity</p>', unsafe_allow_html=True)
