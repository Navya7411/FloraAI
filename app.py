
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import os
from PIL import Image
import matplotlib.pyplot as plt

# -----------------------------------------
# FLORAAI - PLANT DISEASE DETECTION SYSTEM
# -----------------------------------------

st.set_page_config(
    page_title="FloraAI | Plant Intelligence",
    page_icon="🌿",
    layout="wide"
)

# -----------------------------------------
# CUSTOM DESIGN
# -----------------------------------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #e8f5e9, #f1f8e9, #ffffff);
}
.main-title {
    font-size: 45px;
    font-weight: 800;
    color: #14532d;
    text-align: center;
}
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #386641;
}
.result-box {
    background: #ffffff;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #b7dfbd;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🌿 FloraAI</div>',
            unsafe_allow_html=True)

st.markdown(
    '<div class="subtitle">AI-Powered Plant Disease Detection and Intelligence</div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()

# -----------------------------------------
# LOAD TRAINED MODEL
# -----------------------------------------

@st.cache_resource
def load_model_and_classes():

    model = tf.keras.models.load_model(
        "Plant_Disease_Model.keras",
        compile=False
    )

    with open("class_names.json", "r") as f:
        classes = json.load(f)

    if isinstance(classes, dict):
        classes = list(classes.values())

    return model, classes


try:
    model, class_names = load_model_and_classes()
except Exception as e:
    st.error("Unable to load the AI model or class names.")
    st.code(str(e))
    st.stop()


# -----------------------------------------
# GRAD-CAM MODEL
# -----------------------------------------

@st.cache_resource
def create_gradcam_model():

    base_index = next(
        i for i, layer in enumerate(model.layers)
        if isinstance(layer, tf.keras.Model)
        and any(sub.name == "out_relu" for sub in layer.layers)
    )

    base_model = model.layers[base_index]

    last_conv_layer = base_model.get_layer("out_relu")

    x = base_model.output

    for layer in model.layers[base_index + 1:]:
        x = layer(x)

    grad_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=[last_conv_layer.output, x]
    )

    preprocess_model = tf.keras.Model(
        inputs=model.input,
        outputs=base_model.input
    )

    return grad_model, preprocess_model


try:
    grad_model, preprocess_model = create_gradcam_model()
except Exception as e:
    grad_model = None
    preprocess_model = None


# -----------------------------------------
# IMAGE PREPROCESSING
# -----------------------------------------

def preprocess_image(image):

    image = image.convert("RGB")
    image = image.resize((224, 224))

    img_array = np.array(
        image,
        dtype=np.float32
    )

    img_array = np.expand_dims(img_array, axis=0)

    return img_array


# -----------------------------------------
# GRAD-CAM GENERATION
# -----------------------------------------

def generate_gradcam(img_array, class_index):

    if grad_model is None:
        return None

    input_tensor = tf.convert_to_tensor(img_array)

    processed = preprocess_model(
        input_tensor,
        training=False
    )

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            processed,
            training=False
        )

        class_score = predictions[:, class_index]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:
        return None

    weights = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * weights,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    return heatmap.numpy()


# -----------------------------------------
# DISEASE INFORMATION
# -----------------------------------------

def get_disease_information(class_name):

    name = class_name.replace("___", " - ").replace("_", " ")

    lower_name = class_name.lower()

    if "healthy" in lower_name:

        return (
            "Healthy Plant",
            "The model identifies this image as belonging to a healthy plant class.",
            "Continue regular watering, appropriate sunlight and routine plant monitoring."
        )

    elif "bacterial" in lower_name:

        return (
            "Possible Bacterial Disease",
            "The predicted class is associated with a bacterial plant disease.",
            "Avoid unnecessary leaf wetness, maintain garden hygiene and seek expert advice."
        )

    elif "virus" in lower_name or "yellow_leaf_curl" in lower_name:

        return (
            "Possible Viral Disease",
            "The predicted class is associated with a viral plant disease.",
            "Monitor affected plants and manage insect vectors with locally recommended methods."
        )

    elif "mite" in lower_name:

        return (
            "Possible Pest Damage",
            "The predicted class is associated with mite damage.",
            "Inspect leaves carefully and seek suitable pest-management advice."
        )

    elif "rust" in lower_name:

        return (
            "Possible Rust Disease",
            "The predicted class is associated with a rust disease.",
            "Monitor leaf symptoms, improve airflow and avoid prolonged leaf wetness."
        )

    elif "mildew" in lower_name:

        return (
            "Possible Mildew Disease",
            "The predicted class is associated with mildew.",
            "Improve airflow and follow appropriate crop-management guidance."
        )

    else:

        return (
            "Possible Plant Disease",
            "The model has identified a disease-related class. This prediction requires verification.",
            "Remove unnecessary plant debris, monitor affected leaves and consult an agricultural expert."
        )


# -----------------------------------------
# SIDEBAR
# -----------------------------------------

with st.sidebar:

    st.title("🌱 FloraAI")

    st.write("Plant Intelligence Dashboard")

    st.divider()

    st.subheader("Model Information")

    st.write("**Architecture:** MobileNetV2")

    st.write("**Input Size:** 224 × 224")

    st.write("**Classification Classes:**", len(class_names))

    st.write("**Framework:** TensorFlow / Keras")

    st.divider()

    st.info(
        "FloraAI provides AI-based image predictions "
        "for educational and research purposes."
    )


# -----------------------------------------
# MAIN DASHBOARD
# -----------------------------------------

col1, col2 = st.columns([1, 1])

with col1:

    st.subheader("📸 Upload Plant Image")

    uploaded_file = st.file_uploader(
        "Choose a plant leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        original_image = Image.open(uploaded_file).convert("RGB")

        st.image(
            original_image,
            caption="Uploaded Plant Image",
            use_container_width=True
        )

with col2:

    st.subheader("🔬 AI Analysis")

    st.write(
        "Upload a clear image of a plant leaf to obtain "
        "a prediction from the trained MobileNetV2 model."
    )

    st.write("")

    analyze_button = st.button(
        "🌿 Analyze Plant Image",
        use_container_width=True,
        type="primary",
        disabled=uploaded_file is None
    )


# -----------------------------------------
# PREDICTION
# -----------------------------------------

if uploaded_file is not None and analyze_button:

    with st.spinner("FloraAI is analyzing your plant image..."):

        try:

            img_array = preprocess_image(original_image)

            predictions = model.predict(
                img_array,
                verbose=0
            )[0]

            top_indices = np.argsort(predictions)[::-1][:3]

            predicted_index = int(top_indices[0])

            predicted_class = class_names[predicted_index]

            confidence = float(predictions[predicted_index]) * 100

            st.divider()

            st.header("📊 Prediction Results")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.markdown(
                    '<div class="result-box">',
                    unsafe_allow_html=True
                )

                st.metric(
                    "Predicted Class",
                    predicted_class.replace("___", " - ").replace("_", " ")
                )

                st.markdown("</div>", unsafe_allow_html=True)

            with result_col2:

                st.markdown(
                    '<div class="result-box">',
                    unsafe_allow_html=True
                )

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )

                st.markdown("</div>", unsafe_allow_html=True)

            # TOP 3 PREDICTIONS

            st.subheader("🏆 Top 3 Predictions")

            for index in top_indices:

                class_label = class_names[index].replace(
                    "___", " - "
                ).replace("_", " ")

                score = float(predictions[index]) * 100

                st.write(f"**{class_label} — {score:.2f}%**")

                st.progress(
                    float(np.clip(predictions[index], 0, 1))
                )

            # DISEASE INFORMATION

            st.divider()

            st.subheader("🌿 Plant Health Information")

            title, description, advice = get_disease_information(
                predicted_class
            )

            st.markdown(f"### {title}")

            st.write(description)

            st.markdown("**Recommended Care Guidance**")

            st.info(advice)

            # GRAD-CAM

            st.divider()

            st.subheader("🔥 Grad-CAM Visualization")

            if grad_model is not None:

                heatmap = generate_gradcam(
                    img_array,
                    predicted_index
                )

                if heatmap is not None:

                    heatmap = tf.image.resize(
                        heatmap[..., np.newaxis],
                        (224, 224)
                    ).numpy().squeeze()

                    resized_image = original_image.resize((224, 224))

                    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

                    axes[0].imshow(resized_image)
                    axes[0].set_title("Original Image")
                    axes[0].axis("off")

                    axes[1].imshow(heatmap, cmap="jet")
                    axes[1].set_title("Grad-CAM Heatmap")
                    axes[1].axis("off")

                    axes[2].imshow(resized_image)
                    axes[2].imshow(
                        heatmap,
                        cmap="jet",
                        alpha=0.4
                    )
                    axes[2].set_title("Grad-CAM Overlay")
                    axes[2].axis("off")

                    plt.tight_layout()

                    st.pyplot(fig)

                    plt.close(fig)

                    st.caption(
                        "Grad-CAM highlights image regions that influenced "
                        "the model prediction. It does not confirm the exact "
                        "location of a disease."
                    )

                else:

                    st.warning("Grad-CAM could not be generated.")

            else:

                st.warning(
                    "Grad-CAM is unavailable for this model configuration."
                )

            # DISCLAIMER

            st.divider()

            st.warning(
                "Research Disclaimer: Predictions are based on the "
                "PlantVillage-trained classification model. High confidence "
                "does not guarantee a correct diagnosis. Real-world images, "
                "lighting and backgrounds may affect accuracy. Verify results "
                "with an agricultural expert before taking action."
            )

        except Exception as e:

            st.error("An error occurred during prediction.")

            st.exception(e)


# -----------------------------------------
# FOOTER
# -----------------------------------------

st.divider()

st.markdown(
    """
    <center>
    <p style='color:#386641;'>
    🌿 FloraAI | AI-Powered Plant Disease Detection
    <br>
    Developed using TensorFlow, MobileNetV2 and Streamlit
    </p>
    </center>
    """,
    unsafe_allow_html=True
)
