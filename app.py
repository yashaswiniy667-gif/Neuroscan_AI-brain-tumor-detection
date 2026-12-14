import os
import json
import uuid
import numpy as np
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image, ImageFilter

from config import (
    MODEL_PATH,
    BEST_WEIGHTS_PATH,
    CLASS_NAMES_PATH,
    UPLOAD_FOLDER,
    IMG_SIZE,
    MEDICAL_DISCLAIMER,
)
from database import (
    save_prediction,
    get_user_predictions,
    get_prediction_by_id,
    update_prediction_report_path,
    get_user_by_id,
    update_user_profile,
)
from auth import (
    init_session_state,
    is_authenticated,
    require_auth,
    logout_user,
    change_user_password,
    render_login_page,
    render_register_page,
)
from welcome import render_welcome_page
from dashboard import render_dashboard
from patient_records import render_patient_intake_form, render_patient_records_page
from pdf_generator import generate_mri_pdf_report


# ============================================================
# 1. STREAMLIT PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NeuroScan AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 36px;
        font-weight: 800;
        color: #0A2540;
        margin-bottom: 4px;
    }
    .subtitle {
        font-size: 16px;
        color: #475569;
        margin-bottom: 22px;
    }
    .section-title {
        font-size: 22px;
        font-weight: 700;
        color: #0A2540;
        margin-top: 20px;
        margin-bottom: 10px;
    }
    .quality-card {
        padding: 16px;
        border-radius: 12px;
        background-color: #F0F6FF;
        border: 1px solid #BFDBFE;
        margin-bottom: 10px;
    }
    .small-text {
        color: #475569;
        font-size: 13px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. LOAD TRAINED MODEL & CLASS NAMES (PRESERVED)
# ============================================================

@st.cache_resource
def load_neuroscan_model():
    if os.path.exists(MODEL_PATH):
        return tf.keras.models.load_model(MODEL_PATH)

    if os.path.exists(BEST_WEIGHTS_PATH):
        from tensorflow.keras import layers, models
        from tensorflow.keras.applications import MobileNetV2

        data_augmentation = tf.keras.Sequential(
            [
                layers.RandomFlip("horizontal"),
                layers.RandomRotation(0.10),
                layers.RandomZoom(0.10),
                layers.RandomTranslation(height_factor=0.05, width_factor=0.05),
            ],
            name="data_augmentation",
        )
        base_model = MobileNetV2(
            input_shape=(224, 224, 3),
            include_top=False,
            weights=None,
        )
        base_model.trainable = False

        inputs = layers.Input(shape=(224, 224, 3), name="brain_mri_input")
        x = data_augmentation(inputs)
        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
        x = base_model(x, training=False)
        x = layers.Activation("linear", name="mobilenetv2_features")(x)
        x = layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
        x = layers.Dropout(0.30, name="dropout")(x)
        outputs = layers.Dense(4, activation="softmax", name="classification_output")(x)

        reconstructed = models.Model(inputs=inputs, outputs=outputs, name="NeuroScan_AI")
        reconstructed.load_weights(BEST_WEIGHTS_PATH)
        return reconstructed

    return None


@st.cache_data
def load_class_names():
    if not os.path.exists(CLASS_NAMES_PATH):
        return ["glioma", "meningioma", "notumor", "pituitary"]

    with open(CLASS_NAMES_PATH, "r") as file:
        return json.load(file)


# ============================================================
# 4. EXISTING AI HELPER FUNCTIONS (PRESERVED)
# ============================================================

def get_display_name(class_name):
    class_name_map = {
        "glioma": "Glioma",
        "meningioma": "Meningioma",
        "notumor": "No Tumor",
        "pituitary": "Pituitary Tumor",
    }
    return class_name_map.get(class_name.lower(), class_name)


def prepare_image(image):
    image = image.convert("RGB")
    image = image.resize(IMG_SIZE)
    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)
    # MobileNetV2 preprocess_input() is inside the saved model.
    return image_array


def calculate_mri_quality(image):
    image_rgb = image.convert("RGB")
    image_array = np.array(image_rgb).astype(np.float32)
    gray = np.mean(image_array, axis=2)

    width, height = image_rgb.size
    resolution_ok = width >= 128 and height >= 128

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    blurred = image_rgb.filter(ImageFilter.GaussianBlur(radius=1))
    blurred_array = np.array(blurred).astype(np.float32)
    sharpness = float(np.var(image_array - blurred_array))

    image_min = float(np.min(gray))
    image_max = float(np.max(gray))
    dynamic_range = image_max - image_min
    mostly_blank = contrast < 5 or dynamic_range < 10

    checks = []
    checks.append(
        {
            "name": "Resolution",
            "status": "Good" if resolution_ok else "Low",
            "value": f"{width} × {height}",
        }
    )

    if 20 <= brightness <= 235:
        brightness_status = "Good"
    elif brightness < 20:
        brightness_status = "Too Dark"
    else:
        brightness_status = "Too Bright"
    checks.append(
        {"name": "Brightness", "status": brightness_status, "value": f"{brightness:.1f}"}
    )

    if contrast >= 20:
        contrast_status = "Good"
    elif contrast >= 10:
        contrast_status = "Moderate"
    else:
        contrast_status = "Low"
    checks.append(
        {"name": "Contrast", "status": contrast_status, "value": f"{contrast:.1f}"}
    )

    if sharpness >= 8:
        sharpness_status = "Good"
    elif sharpness >= 3:
        sharpness_status = "Moderate"
    else:
        sharpness_status = "Blurry"
    checks.append(
        {"name": "Sharpness", "status": sharpness_status, "value": f"{sharpness:.2f}"}
    )

    checks.append(
        {
            "name": "Image Content",
            "status": "Potentially Blank" if mostly_blank else "Valid Image",
            "value": f"Range: {dynamic_range:.1f}",
        }
    )

    score = 0
    if resolution_ok:
        score += 20
    if 20 <= brightness <= 235:
        score += 20
    elif 10 <= brightness <= 245:
        score += 10
    if contrast >= 20:
        score += 20
    elif contrast >= 10:
        score += 10
    if sharpness >= 8:
        score += 20
    elif sharpness >= 3:
        score += 10
    if not mostly_blank:
        score += 20

    if score >= 80:
        quality_label = "Good Quality"
        quality_type = "success"
    elif score >= 60:
        quality_label = "Acceptable Quality"
        quality_type = "warning"
    else:
        quality_label = "Poor Quality"
        quality_type = "error"

    return {
        "score": score,
        "label": quality_label,
        "type": quality_type,
        "checks": checks,
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness,
        "resolution": f"{width} × {height}",
        "mostly_blank": mostly_blank,
    }


def predict_image(model, class_names, image):
    image_array = prepare_image(image)
    predictions = model.predict(image_array, verbose=0)[0]
    predicted_index = int(np.argmax(predictions))
    predicted_class = class_names[predicted_index]
    confidence = float(predictions[predicted_index] * 100)
    return predicted_class, confidence, predictions, image_array, predicted_index


def find_gradcam_feature_layer(model):
    preferred_names = [
        "mobilenetv2_features",
        "mobilenetv2_feature_extractor",
        "cnn_features",
    ]
    for layer_name in preferred_names:
        try:
            return model.get_layer(layer_name)
        except Exception:
            pass

    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and "mobilenetv2" in layer.name.lower():
            for sublayer in reversed(layer.layers):
                if isinstance(sublayer, tf.keras.layers.Conv2D):
                    return sublayer
    return None


def generate_gradcam(model, image_array, predicted_index):
    feature_layer = find_gradcam_feature_layer(model)
    if feature_layer is None:
        raise ValueError(
            "Grad-CAM feature layer was not found. "
            "Please make sure the model was trained using train_model.py."
        )

    try:
        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[feature_layer.output, model.output],
        )
    except Exception as error:
        raise ValueError("Could not construct the Grad-CAM model: " + str(error))

    with tf.GradientTape() as tape:
        feature_maps, predictions = grad_model(image_array, training=False)
        class_score = predictions[:, predicted_index]

    gradients = tape.gradient(class_score, feature_maps)
    if gradients is None:
        raise ValueError("Gradients could not be calculated.")

    pooled_gradients = tf.reduce_mean(gradients, axis=(1, 2))
    feature_maps = feature_maps[0]
    pooled_gradients = pooled_gradients[0]

    heatmap = tf.reduce_sum(feature_maps * pooled_gradients, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    maximum = tf.reduce_max(heatmap)
    if float(maximum) == 0:
        raise ValueError("Grad-CAM produced an empty heatmap.")

    heatmap = heatmap / (maximum + 1e-8)
    return heatmap.numpy()


def create_gradcam_overlay(image, heatmap, alpha=0.45):
    original_image = image.convert("RGB").resize(IMG_SIZE)
    original_array = np.array(original_image).astype(np.float32)

    heatmap_image = Image.fromarray(np.uint8(heatmap * 255)).resize(IMG_SIZE)
    heatmap_array = np.array(heatmap_image)

    cmap = plt.get_cmap("jet")
    colored_heatmap = (cmap(heatmap_array / 255.0)[:, :, :3] * 255).astype(np.float32)

    overlay = (1 - alpha) * original_array + alpha * colored_heatmap
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    return Image.fromarray(overlay)


# ============================================================
# 5. PROTECTED PAGES
# ============================================================

def render_new_mri_analysis_page(user: dict, model, class_names):
    """Integrate Patient Info -> MRI Upload -> Quality -> Prediction -> Grad-CAM -> MongoDB -> PDF."""
    user_id = user["user_id"]

    st.markdown('<div class="main-title">🧠 New Brain MRI Analysis</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Step 1: Enter Patient Information • Step 2: Upload MRI & Run AI Screening</div>',
        unsafe_allow_html=True,
    )

    with st.expander("📋 Step 1: Patient Information", expanded=not bool(st.session_state.get("active_patient"))):
        active_patient = render_patient_intake_form(user_id)

    active_patient = st.session_state.get("active_patient")
    if not active_patient:
        st.info("Please complete and save Patient Information above before uploading an MRI scan.")
        return

    st.success(
        f"Active Patient: **{active_patient['patient_name']}** "
        f"(ID: `{active_patient['patient_id']}` • Age: {active_patient['age']} • "
        f"Gender: {active_patient['gender']} • Scan Date: {active_patient['scan_date']})"
    )

    st.markdown('<div class="section-title">📤 Step 2: Upload Brain MRI Image</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Choose an MRI image", type=["jpg", "jpeg", "png"])

    if uploaded_file is None:
        return

    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception as error:
        st.error(f"Unable to read the uploaded image: {error}")
        return

    scan_sig = (
        f"{user_id}|{active_patient['patient_id']}|{active_patient['scan_date']}|"
        f"{uploaded_file.name}|{uploaded_file.size}"
    )

    cached = st.session_state.get("last_prediction")
    if not cached or cached.get("scan_sig") != scan_sig:
        prediction_id = str(uuid.uuid4())
        user_upload_dir = os.path.join(UPLOAD_FOLDER, user_id)
        os.makedirs(user_upload_dir, exist_ok=True)

        safe_name = os.path.basename(uploaded_file.name)
        upload_path = os.path.join(user_upload_dir, f"{prediction_id}_{safe_name}")
        image.save(upload_path)

        quality = calculate_mri_quality(image)

        with st.spinner("Processing MRI image with MobileNetV2..."):
            (
                predicted_class,
                confidence,
                probabilities,
                image_array,
                predicted_index,
            ) = predict_image(model, class_names, image)

        heatmap = None
        overlay = None
        gradcam_path = ""
        gradcam_error = None

        try:
            with st.spinner("Generating Grad-CAM explanation..."):
                heatmap = generate_gradcam(model, image_array, predicted_index)
                overlay = create_gradcam_overlay(image, heatmap)
                gradcam_path = os.path.join(user_upload_dir, f"{prediction_id}_gradcam.png")
                overlay.save(gradcam_path)
        except Exception as err:
            gradcam_error = str(err)

        prob_dict = {
            cls_name: float(probabilities[i]) for i, cls_name in enumerate(class_names)
        }

        saved_ok, saved_record = save_prediction(
            user_id=user_id,
            patient_id=active_patient["patient_id"],
            patient_name=active_patient["patient_name"],
            age=active_patient["age"],
            gender=active_patient["gender"],
            phone=active_patient.get("phone", ""),
            scan_date=active_patient["scan_date"],
            clinical_notes=active_patient.get("clinical_notes", ""),
            predicted_class=predicted_class,
            confidence=confidence,
            class_probabilities=prob_dict,
            mri_quality_score=quality["score"],
            mri_quality_label=quality["label"],
            image_path=upload_path,
            gradcam_image_path=gradcam_path,
            prediction_id=prediction_id,
        )

        report_path = ""
        if saved_ok:
            try:
                report_path = generate_mri_pdf_report(saved_record)
                update_prediction_report_path(user_id, prediction_id, report_path)
                saved_record["report_path"] = report_path
            except Exception as pdf_err:
                st.warning(f"Prediction saved, but PDF generation encountered an issue: {pdf_err}")
        else:
            st.error(saved_record)
            saved_record = None

        cached = {
            "scan_sig": scan_sig,
            "quality": quality,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": [float(p) for p in probabilities],
            "heatmap": heatmap,
            "overlay": overlay,
            "gradcam_error": gradcam_error,
            "record": saved_record,
            "report_path": report_path,
        }
        st.session_state["last_prediction"] = cached

    # Render results from cached analysis
    quality = cached["quality"]
    quality_score = quality["score"]
    predicted_class = cached["predicted_class"]
    confidence = cached["confidence"]
    probabilities = cached["probabilities"]
    heatmap = cached["heatmap"]
    overlay = cached["overlay"]
    gradcam_error = cached["gradcam_error"]
    report_path = cached.get("report_path", "")

    st.markdown('<div class="section-title">🩻 MRI Quality Check</div>', unsafe_allow_html=True)
    st.metric("MRI Quality Score", f"{quality_score}/100")

    if quality["type"] == "success":
        st.success(f"✅ {quality['label']}")
    elif quality["type"] == "warning":
        st.warning(f"⚠️ {quality['label']}")
    else:
        st.error(f"❌ {quality['label']}")

    quality_columns = st.columns(5)
    for column, check in zip(quality_columns, quality["checks"]):
        with column:
            st.markdown(
                f"""
                <div class="quality-card">
                    <b>{check['name']}</b><br>
                    {check['status']}<br>
                    <span class="small-text">{check['value']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if quality_score < 60:
        st.warning(
            "⚠️ The uploaded image has technical quality limitations. "
            "The model prediction may be less reliable."
        )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🧠 Brain MRI Image")
        st.image(image, caption="Uploaded MRI", use_container_width=True)

    with col2:
        st.subheader("🔬 Prediction Result")
        display_name = get_display_name(predicted_class)
        st.success(f"Prediction: {display_name}")
        st.metric("Model Confidence", f"{confidence:.2f}%")

        if report_path and os.path.exists(report_path):
            with open(report_path, "rb") as pdf_file:
                st.download_button(
                    label="📥 DOWNLOAD PDF REPORT",
                    data=pdf_file.read(),
                    file_name=os.path.basename(report_path),
                    mime="application/pdf",
                    type="primary",
                    use_container_width=True,
                )

    st.subheader("📊 Class Probabilities")
    for i, cls_name in enumerate(class_names):
        probability = float(probabilities[i])
        st.write(f"**{get_display_name(cls_name)}: {probability * 100:.2f}%**")
        st.progress(probability)

    st.subheader("📌 Confidence Assessment")
    if confidence >= 80:
        st.success(f"🟢 High model confidence: {confidence:.2f}%")
    elif confidence >= 60:
        st.warning(f"🟡 Moderate model confidence: {confidence:.2f}%")
    else:
        st.error(
            f"🔴 Low model confidence: {confidence:.2f}%. "
            "The AI prediction should be treated as uncertain."
        )

    st.subheader("🔥 Grad-CAM Explainability")
    st.write(
        "Grad-CAM highlights the regions of the MRI image that contributed "
        "most strongly to the model's predicted class."
    )

    if gradcam_error is None and heatmap is not None and overlay is not None:
        grad_col1, grad_col2, grad_col3 = st.columns(3)
        with grad_col1:
            st.write("**Original MRI**")
            st.image(image, use_container_width=True)
        with grad_col2:
            st.write("**Grad-CAM Heatmap**")
            st.image(heatmap, caption="Model Attention", use_container_width=True)
        with grad_col3:
            st.write("**Grad-CAM Overlay**")
            st.image(overlay, caption="MRI + Model Attention", use_container_width=True)

        st.info(
            "💡 Brighter regions indicate areas that contributed more strongly to the "
            "model's prediction. Grad-CAM provides model explainability; it is not tumor segmentation."
        )
    else:
        st.error("❌ Grad-CAM could not be generated.")
        if gradcam_error:
            st.caption(f"Technical information: {gradcam_error}")

    st.warning(f"⚠️ {MEDICAL_DISCLAIMER}")


def _ensure_report_exists(user_id: str, record: dict) -> str:
    """Return existing PDF path or generate it on-demand for a prediction record."""
    rpath = record.get("report_path", "")
    if rpath and os.path.exists(rpath):
        return rpath
    rpath = generate_mri_pdf_report(record)
    update_prediction_report_path(user_id, record["prediction_id"], rpath)
    return rpath


def render_prediction_history_page(user: dict):
    """Render Prediction History page scoped strictly to the logged-in user."""
    user_id = user["user_id"]
    st.title("📜 Prediction History")
    st.caption("Search, filter, inspect Grad-CAM visualizations, and download PDF reports.")

    f_col1, f_col2 = st.columns([2, 1])
    with f_col1:
        search_query = st.text_input(
            "Search Patient Records",
            placeholder="Search by Patient ID, Patient Name, or Prediction ID...",
        )
    with f_col2:
        category_filter = st.selectbox(
            "Filter by Prediction Category",
            options=["All", "glioma", "meningioma", "notumor", "pituitary"],
            format_func=lambda c: "All Categories" if c == "All" else get_display_name(c),
        )

    records = get_user_predictions(
        user_id=user_id,
        search_query=search_query,
        category_filter=category_filter,
    )

    if not records:
        st.info("No prediction records found matching your criteria.")
        return

    # Header Row
    h1, h2, h3, h4, h5, h6 = st.columns([1.1, 1.5, 1.0, 1.2, 0.9, 1.5])
    h1.markdown("**Patient ID**")
    h2.markdown("**Patient Name**")
    h3.markdown("**Scan Date**")
    h4.markdown("**Prediction**")
    h5.markdown("**Confidence**")
    h6.markdown("**Action**")
    st.divider()

    for rec in records:
        pred_id = rec["prediction_id"]
        c1, c2, c3, c4, c5, c6 = st.columns([1.1, 1.5, 1.0, 1.2, 0.9, 1.5])
        c1.write(rec.get("patient_id", ""))
        c2.write(rec.get("patient_name", ""))
        c3.write(rec.get("scan_date", ""))
        c4.write(get_display_name(rec.get("predicted_class", "")))
        c5.write(f"{float(rec.get('confidence', 0)):.2f}%")

        with c6:
            b1, b2 = st.columns(2)
            with b1:
                if st.button("👁️ View", key=f"view_{pred_id}", use_container_width=True):
                    st.session_state["selected_history_id"] = pred_id
            with b2:
                pdf_path = _ensure_report_exists(user_id, rec)
                with open(pdf_path, "rb") as f:
                    st.download_button(
                        "📥 PDF",
                        data=f.read(),
                        file_name=os.path.basename(pdf_path),
                        mime="application/pdf",
                        key=f"dl_{pred_id}",
                        use_container_width=True,
                    )

    selected_id = st.session_state.get("selected_history_id")
    if selected_id:
        detail = get_prediction_by_id(user_id, selected_id)
        if detail:
            st.markdown("---")
            st.subheader(
                f"🔍 Prediction Details — {detail.get('patient_name')} (`{detail.get('patient_id')}`)"
            )
            d1, d2, d3 = st.columns(3)
            d1.metric("Predicted Class", get_display_name(detail.get("predicted_class", "")))
            d2.metric("Confidence", f"{float(detail.get('confidence', 0)):.2f}%")
            d3.metric(
                "MRI Quality Score",
                f"{detail.get('mri_quality_score', 'N/A')}/100 ({detail.get('mri_quality_label', '')})",
            )

            img_c1, img_c2 = st.columns(2)
            with img_c1:
                orig_p = detail.get("image_path", "")
                if orig_p and os.path.exists(orig_p):
                    st.image(orig_p, caption="Original Brain MRI", use_container_width=True)
                else:
                    st.info("Original MRI image file not found on disk.")
            with img_c2:
                grad_p = detail.get("gradcam_image_path", "")
                if grad_p and os.path.exists(grad_p):
                    st.image(grad_p, caption="Grad-CAM Overlay", use_container_width=True)
                else:
                    st.info("Grad-CAM image not available for this record.")

            if detail.get("clinical_notes"):
                st.info(f"**Clinical Notes:** {detail['clinical_notes']}")


def render_reports_page(user: dict):
    """Render Reports archive page for downloading previously generated PDFs."""
    user_id = user["user_id"]
    st.title("📄 Generated PDF Reports")
    st.caption("Access and download all clinical screening PDF reports for your patients.")

    records = get_user_predictions(user_id=user_id)
    if not records:
        st.info("No reports available yet. Complete an MRI analysis to generate your first PDF report.")
        return

    for rec in records:
        pred_id = rec["prediction_id"]
        report_id = f"NS-{pred_id[:8].upper()}"
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([1.3, 1.8, 1.4, 1.2])
            c1.markdown(f"**{report_id}**")
            c1.caption(f"Scan Date: {rec.get('scan_date', '')}")
            c2.markdown(f"**{rec.get('patient_name', '')}** (`{rec.get('patient_id', '')}`)")
            c2.caption(f"Age: {rec.get('age', '')} | Gender: {rec.get('gender', '')}")
            c3.markdown(f"**{get_display_name(rec.get('predicted_class', ''))}**")
            c3.caption(f"Confidence: {float(rec.get('confidence', 0)):.2f}%")
            with c4:
                pdf_path = _ensure_report_exists(user_id, rec)
                with open(pdf_path, "rb") as f:
                    st.download_button(
                        "📥 DOWNLOAD PDF REPORT",
                        data=f.read(),
                        file_name=os.path.basename(pdf_path),
                        mime="application/pdf",
                        key=f"rep_dl_{pred_id}",
                        type="primary",
                        use_container_width=True,
                    )


def render_profile_page(user: dict):
    """Render Profile Management page (view info, update name/phone, change password)."""
    user_id = user["user_id"]
    fresh_user = get_user_by_id(user_id) or user

    st.title("👤 My Profile")
    st.caption("Manage your account details and security settings.")

    created_at = fresh_user.get("created_at")
    created_str = created_at.strftime("%Y-%m-%d %H:%M UTC") if hasattr(created_at, "strftime") else str(created_at or "N/A")

    info_col, pass_col = st.columns(2, gap="large")

    with info_col:
        st.subheader("Profile Information")
        with st.form("profile_update_form"):
            st.text_input("Email Address", value=fresh_user.get("email", ""), disabled=True)
            st.text_input("Account Created", value=created_str, disabled=True)
            full_name = st.text_input("Full Name", value=fresh_user.get("full_name", ""))
            phone = st.text_input("Phone Number", value=fresh_user.get("phone", ""))
            save_btn = st.form_submit_button("Update Profile", type="primary", use_container_width=True)

            if save_btn:
                if not full_name.strip():
                    st.error("Full Name cannot be empty.")
                else:
                    ok, msg = update_user_profile(user_id, full_name, phone)
                    if ok:
                        st.session_state["user"]["full_name"] = full_name.strip()
                        st.session_state["user"]["phone"] = phone.strip()
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

    with pass_col:
        st.subheader("Change Password")
        with st.form("password_change_form", clear_on_submit=True):
            old_pw = st.text_input("Current Password", type="password")
            new_pw = st.text_input("New Password", type="password")
            confirm_pw = st.text_input("Confirm New Password", type="password")
            pw_btn = st.form_submit_button("Change Password", type="primary", use_container_width=True)

            if pw_btn:
                ok, msg = change_user_password(user_id, old_pw, new_pw, confirm_pw)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)


# ============================================================
# 6. MAIN APPLICATION ROUTER
# ============================================================

def main():
    init_session_state()

    # Unauthenticated Flow: Welcome / Login / Register ONLY
    if not is_authenticated():
        auth_page = st.session_state.get("auth_page", "welcome")
        if auth_page == "login":
            render_login_page()
        elif auth_page == "register":
            render_register_page()
        else:
            render_welcome_page()
        return

    # Authenticated Flow
    if not require_auth():
        return

    user = st.session_state["user"]

    # Sidebar Navigation
    with st.sidebar:
        st.markdown("## 🧠 NEUROSCAN AI")
        st.caption(f"Signed in as **{user.get('full_name', '')}**")
        st.divider()

        nav_items = [
            ("Dashboard", "📊 Dashboard"),
            ("New MRI Analysis", "🧠 New MRI Analysis"),
            ("Patient Records", "👥 Patient Records"),
            ("Prediction History", "📜 Prediction History"),
            ("Reports", "📄 Reports"),
            ("My Profile", "👤 My Profile"),
        ]
        current_nav = st.session_state.get("nav_page", "Dashboard")
        for key, label in nav_items:
            btn_type = "primary" if current_nav == key else "secondary"
            if st.button(label, key=f"nav_{key}", type=btn_type, use_container_width=True):
                st.session_state["nav_page"] = key
                st.rerun()

        st.divider()
        if st.button("🚪 Logout", key="nav_logout", use_container_width=True):
            logout_user()
            st.rerun()

    # Load model only when needed (New MRI Analysis) or verify availability
    page = st.session_state.get("nav_page", "Dashboard")

    if page == "Dashboard":
        render_dashboard(user)
    elif page == "New MRI Analysis":
        model = load_neuroscan_model()
        class_names = load_class_names()
        if model is None:
            st.error("❌ Model not found.")
            st.info("Please ensure model/neuroscan_ai_model.keras or model/neuroscan_best.weights.h5 exists.")
            st.stop()
        render_new_mri_analysis_page(user, model, class_names)
    elif page == "Patient Records":
        render_patient_records_page(user)
    elif page == "Prediction History":
        render_prediction_history_page(user)
    elif page == "Reports":
        render_reports_page(user)
    elif page == "My Profile":
        render_profile_page(user)


if __name__ == "__main__":
    main()
