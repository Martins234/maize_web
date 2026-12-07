import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
import matplotlib


# ============================================================
# MODEL CONFIGURATION
# ============================================================

#CLASSIFIER_MODEL_PATH = (
    #r"C:\Users\DR. MARTINS\Desktop\ML_Codes\maize"
    #r"\Maize_Check_EfficientNetV2B0"
    #r"\maize_check_efficientnetv2b0_best.h5"
#)

#CLASS_NAMES_PATH = (
    #r"C:\Users\DR. MARTINS\Desktop\ML_Codes\maize"
    #r"\Maize_Check_EfficientNetV2B0"
    #r"\class_names.json"
#)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "Maize_Check_EfficientNetV2B0"

CLASSIFIER_MODEL_PATH = MODEL_DIR / "maize_check_efficientnetv2b0_best.h5"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"


EXPECTED_CLASS_NAMES = ["Cercospora_Leaf_Spot", 
                        "Common_Rust", 
                        "Healthy", 
                        "Northern_Leaf_Blight"]

NUM_CLASSES = len(EXPECTED_CLASS_NAMES)

# Must match the image dimensions used during training.
IMAGE_SIZE = 224

# Set this to match your training preprocessing: "0_255", "0_1", or "-1_1"
INPUT_NORMALIZATION = "0_255"

DEFAULT_CONFIDENCE_THRESHOLD = 0.50

SUPPORTED_EXTENSIONS = {
    ".png", ".jpg", ".jpeg",
    ".bmp", ".tif", ".tiff"
}


# ============================================================
# STREAMLIT PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Maize Check | EfficientNetV2B0",
    page_icon="🌽",
    layout="wide"
)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource(show_spinner="Loading EfficientNetV2B0 Keras model...")
def load_classifier():
    if not os.path.isfile(CLASSIFIER_MODEL_PATH):
        raise FileNotFoundError(
            f"Keras model not found:\n{CLASSIFIER_MODEL_PATH}"
        )

    model = tf.keras.models.load_model(CLASSIFIER_MODEL_PATH)
    return model


# ============================================================
# LOAD CLASS NAMES
# ============================================================

def load_class_names():
    if not os.path.isfile(CLASS_NAMES_PATH):
        raise FileNotFoundError(
            f"Class names file not found:\n{CLASS_NAMES_PATH}"
        )

    with open(
        CLASS_NAMES_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        data = json.load(file)

    if isinstance(data, list):
        class_names = data
    elif isinstance(data, dict):
        class_names = (
            data.get("class_names")
            or data.get("classes")
            or data.get("classes_names")
        )
        if class_names is None:
            try:
                class_names = [
                    data[str(i)]
                    for i in range(len(data))
                ]
            except (KeyError, TypeError):
                class_names = None
    else:
        class_names = None

    if not class_names:
        raise ValueError(
            "Could not interpret class_names.json."
        )

    class_names = [
        str(name).strip()
        for name in class_names
    ]

    if len(class_names) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} class names, "
            f"but found {len(class_names)}."
        )

    # Validate class names without case sensitivity
    expected_normalised = [
        name.strip().casefold()
        for name in EXPECTED_CLASS_NAMES
    ]

    found_normalised = [
        name.strip().casefold()
        for name in class_names
    ]

    if found_normalised != expected_normalised:
        raise ValueError(
            "Class order does not match the expected training order.\n"
            f"Expected: {EXPECTED_CLASS_NAMES}\n"
            f"Found: {class_names}"
        )

    return class_names


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    if INPUT_NORMALIZATION == "0_255":
        pass
    elif INPUT_NORMALIZATION == "0_1":
        image_array = image_array / 255.0
    elif INPUT_NORMALIZATION == "-1_1":
        image_array = (image_array / 127.5) - 1.0
    else:
        raise ValueError(
            "Unsupported INPUT_NORMALIZATION setting."
        )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array



# ============================================================
# GRAD-CAM++ IMPLEMENTATION (TensorFlow / Keras)
# Graph-safe implementation for nested EfficientNetV2B0
# ============================================================

def find_last_conv_layer(container):
    """
    Recursively locate the last Conv2D layer.
    """
    for layer in reversed(container.layers):

        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer

        if isinstance(layer, tf.keras.Model):
            found = find_last_conv_layer(layer)

            if found is not None:
                return found

    return None


def find_backbone(model):
    """
    Identify the nested feature extraction model containing
    the EfficientNetV2B0 convolutional layers.
    """

    candidates = []

    for index, layer in enumerate(model.layers):

        if isinstance(layer, tf.keras.Model):

            conv_layer = find_last_conv_layer(layer)

            if conv_layer is not None:
                candidates.append(
                    (index, layer, conv_layer)
                )

    if not candidates:
        raise ValueError(
            "No nested CNN backbone containing Conv2D layers "
            "was found in the classifier."
        )

    return candidates[-1]


def apply_classification_head(backbone_output, model, backbone_index):
    """
    Apply the original trained classification head
    after the EfficientNetV2B0 backbone.
    """

    x = backbone_output

    for layer in model.layers[backbone_index + 1:]:

        if isinstance(layer, tf.keras.layers.InputLayer):
            continue

        x = layer(x, training=False)

    return x


def generate_gradcam_plus_plus(
    img_array,
    model,
    pred_index=None
):
    """
    Generate Grad-CAM++ for a classifier containing a
    nested EfficientNetV2B0 backbone.

    Uses the original backbone and classification head.
    Falls back to standard Grad-CAM if higher-order
    gradients are unavailable.
    """

    # --------------------------------------------------------
    # INPUT TENSOR
    # --------------------------------------------------------

    input_tensor = tf.convert_to_tensor(
        img_array,
        dtype=tf.float32
    )

    # --------------------------------------------------------
    # IDENTIFY BACKBONE AND FINAL CONVOLUTIONAL LAYER
    # --------------------------------------------------------

    backbone_index, backbone, conv_layer = find_backbone(model)

    # --------------------------------------------------------
    # APPLY OUTER PREPROCESSING LAYERS
    # --------------------------------------------------------

    x = input_tensor

    for layer in model.layers[:backbone_index]:

        if isinstance(layer, tf.keras.layers.InputLayer):
            continue

        x = layer(x, training=False)

    # --------------------------------------------------------
    # CREATE A CONNECTED FEATURE EXTRACTION MODEL
    # --------------------------------------------------------

    feature_model = tf.keras.Model(
        inputs=backbone.inputs,
        outputs=[
            conv_layer.output,
            backbone.output
        ],
        name="GradCAM_Feature_Model"
    )

    # --------------------------------------------------------
    # GENERATE CONVOLUTIONAL FEATURES AND PREDICTIONS
    # --------------------------------------------------------

    with tf.GradientTape() as tape:

        conv_outputs, backbone_output = feature_model(
            x,
            training=False
        )

        predictions = apply_classification_head(
            backbone_output,
            model,
            backbone_index
        )

        if pred_index is None:

            pred_index = tf.argmax(
                predictions[0],
                output_type=tf.int32
            )

        else:

            pred_index = tf.cast(
                pred_index,
                tf.int32
            )

        class_score = predictions[:, pred_index]

    # --------------------------------------------------------
    # FIRST-ORDER GRADIENT
    # --------------------------------------------------------

    grads = tape.gradient(
        class_score,
        conv_outputs
    )

    if grads is None:

        raise RuntimeError(
            "Unable to calculate gradients. "
            "Check the selected convolutional layer."
        )

    conv_values = conv_outputs[0]
    first_grads = grads[0]

    # --------------------------------------------------------
    # GRAD-CAM++ HIGHER-ORDER GRADIENTS
    # --------------------------------------------------------

    try:

        with tf.GradientTape() as tape1:

            tape1.watch(conv_outputs)

            with tf.GradientTape() as tape2:

                tape2.watch(conv_outputs)

                with tf.GradientTape() as tape3:

                    tape3.watch(conv_outputs)

                    conv_higher, backbone_higher = feature_model(
                        x,
                        training=False
                    )

                    predictions_higher = apply_classification_head(
                        backbone_higher,
                        model,
                        backbone_index
                    )

                    score_higher = predictions_higher[:, pred_index]

                first = tape3.gradient(
                    score_higher,
                    conv_higher
                )

            second = tape2.gradient(
                first,
                conv_higher
            )

        third = tape1.gradient(
            second,
            conv_higher
        )

        if first is None or second is None or third is None:

            raise RuntimeError(
                "Higher-order gradients are unavailable."
            )

        conv_values = conv_higher[0]

        first_grads = first[0]
        second_grads = second[0]
        third_grads = third[0]

        # ----------------------------------------------------
        # GRAD-CAM++ ALPHA COEFFICIENTS
        # ----------------------------------------------------

        sum_activations = tf.reduce_sum(
            conv_values,
            axis=(0, 1),
            keepdims=True
        )

        denominator = (
            2.0 * second_grads
            + sum_activations * third_grads
        )

        denominator = tf.where(
            tf.abs(denominator) > 1e-8,
            denominator,
            tf.ones_like(denominator)
        )

        alphas = second_grads / denominator

        alphas = tf.where(
            first_grads > 0.0,
            alphas,
            tf.zeros_like(alphas)
        )

        weights = tf.reduce_sum(
            alphas,
            axis=(0, 1)
        )

        # ----------------------------------------------------
        # GRAD-CAM++ HEATMAP
        # ----------------------------------------------------

        heatmap = tf.reduce_sum(
            conv_values * weights,
            axis=-1
        )

    except Exception:

        # ----------------------------------------------------
        # FALLBACK: STANDARD GRAD-CAM
        # ----------------------------------------------------

        pooled_gradients = tf.reduce_mean(
            first_grads,
            axis=(0, 1)
        )

        heatmap = tf.reduce_sum(
            conv_values * pooled_gradients,
            axis=-1
        )

    # --------------------------------------------------------
    # NORMALISE HEATMAP
    # --------------------------------------------------------

    heatmap = tf.maximum(
        heatmap,
        0.0
    )

    maximum = tf.reduce_max(heatmap)

    heatmap = tf.math.divide_no_nan(
        heatmap,
        maximum
    )

    return heatmap.numpy().astype(np.float32)


# ============================================================
# GRAD-CAM++ OVERLAY
# ============================================================

def superimpose_gradcam(
    original_image,
    heatmap,
    alpha=0.40
):
    """
    Resize the heatmap and superimpose it on the original image.
    """

    image = original_image.convert("RGB")

    width, height = image.size

    heatmap = np.asarray(
        heatmap,
        dtype=np.float32
    )

    heatmap = np.nan_to_num(
        heatmap,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    heatmap = np.clip(
        heatmap,
        0.0,
        1.0
    )

    heatmap_image = Image.fromarray(
        np.uint8(heatmap * 255),
        mode="L"
    )

    heatmap_image = heatmap_image.resize(
        (width, height),
        Image.Resampling.BILINEAR
    )

    colormap = matplotlib.colormaps["jet"]

    coloured = colormap(
        np.asarray(heatmap_image) / 255.0
    )[:, :, :3]

    coloured_image = Image.fromarray(
        np.uint8(coloured * 255),
        mode="RGB"
    )

    overlay = Image.blend(
        image,
        coloured_image,
        alpha=alpha
    )

    return overlay



# ============================================================
# CLASSIFICATION
# ============================================================

def classify_image(image, model):
    input_tensor = preprocess_image(image)
    preds = model.predict(input_tensor)
    output = preds.reshape(-1).astype(np.float32)

    if not (np.all(output >= 0) and np.all(output <= 1) and np.isclose(np.sum(output), 1.0, atol=0.02)):
        exp_values = np.exp(output - np.max(output))
        probabilities = exp_values / np.sum(exp_values)
    else:
        probabilities = output

    return probabilities


def get_prediction(probabilities, class_names, threshold):
    predicted_index = int(np.argmax(probabilities))
    predicted_class = class_names[predicted_index]
    confidence = float(probabilities[predicted_index])

    if confidence >= threshold:
        status = "Prediction meets confidence threshold"
    else:
        status = "Low confidence - further review required"

    return {
        "predicted_index": predicted_index,
        "predicted_class": predicted_class,
        "confidence": confidence,
        "status": status
    }
# ============================================================
# COLOUR-CODED CLASSIFICATION STATUS
# ============================================================

def display_classification_status(predicted_class):
    if predicted_class == "Healthy":
        st.success("Predicted classification: NO TUMOUR")
    elif predicted_class == "Cercospora_Leaf_Spot":
        st.error("Predicted classification: Cercospora_Leaf_Spot")
    elif predicted_class == "Common_Rust":
        st.warning("Predicted classification: Common_Rust")
    elif predicted_class == "Northern_Leaf_Blight":
        st.warning("Predicted classification: Northern_Leaf_Blight")

# ============================================================
# PROBABILITY TABLE
# ============================================================
def display_probability_table(probabilities, class_names):
    df = pd.DataFrame({
        "Class": class_names,
        "Probability (%)": probabilities * 100.0
    })

    df = df.sort_values(
        "Probability (%)",
        ascending=False
    ).reset_index(drop=True)

    display_df = df.copy()
    display_df["Probability (%)"] = (
        display_df["Probability (%)"].map(
            lambda x: f"{x:.2f}%"
        )
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    return df


# ============================================================
# PROCESS ONE IMAGE
# ============================================================

def process_one_image(
    image,
    image_name,
    model,
    class_names,
    confidence_threshold
):
    st.markdown(f"### {image_name}")

    image = image.convert("RGB")

    with st.spinner("Analysing Maize image and generating Grad-CAM++ overlay..."):
        probabilities = classify_image(image, model)

    prediction = get_prediction(
        probabilities,
        class_names,
        confidence_threshold
    )

    predicted_class = prediction["predicted_class"]
    confidence = prediction["confidence"]
    predicted_index = prediction["predicted_index"]

    # --------------------------------------------------------
    # CLASSIFICATION RESULT
    # --------------------------------------------------------

    st.markdown("#### Classification result")

    display_classification_status(predicted_class)

    if confidence < confidence_threshold:
        st.warning(
            "The highest class probability is below the "
            "selected confidence threshold. The result "
            "should be considered uncertain."
        )

    # --------------------------------------------------------
    # ORIGINAL IMAGE (LEFT) & GRAD-CAM++ OVERLAY (RIGHT)
    # --------------------------------------------------------
    st.markdown("#### Visual Explanation (Grad-CAM++)")

    
    try:

        input_tensor = preprocess_image(image)

        heatmap = generate_gradcam_plus_plus(
            input_tensor,
            model,
            predicted_index
        )

        overlay_image = superimpose_gradcam(
            image,
            heatmap,
            alpha=0.40
        )

    except Exception as e:

        overlay_image = None

        st.warning(
            f"Grad-CAM++ generation note: {e}"
        )


    image_cols = st.columns(2)

    with image_cols[0]:
        st.image(
            image,
            caption="Uploaded Maize image",
            use_column_width=True
        )

    
    with image_cols[1]:

        if overlay_image is not None:

            st.image(
                overlay_image,
                caption="Grad-CAM++ Overlay",
                use_column_width=True
            )

        else:

            st.info(
                "Grad-CAM++ overlay could not be generated. "
                "The classification result is displayed independently."
            )


    # --------------------------------------------------------
    # PREDICTION SUMMARY & METRICS
    # --------------------------------------------------------
    st.markdown("#### Prediction summary")
    
    metric_cols = st.columns(3)
    with metric_cols[0]:
        st.metric("Predicted class", predicted_class.upper())
    with metric_cols[1]:
        st.metric("Confidence", f"{confidence * 100:.2f}%")
    with metric_cols[2]:
        st.metric("Threshold", f"{confidence_threshold * 100:.0f}%")

    st.caption(prediction["status"])

    # --------------------------------------------------------
    # PROBABILITY DISTRIBUTION
    # --------------------------------------------------------
    st.markdown("#### Class probability distribution")

    result_df = display_probability_table(
        probabilities,
        class_names
    )

    chart_df = result_df.set_index("Class")
    st.bar_chart(chart_df["Probability (%)"])

    return {
        "Image": image_name,
        "Status": "Processed successfully",
        "Predicted class": predicted_class,
        "Confidence (%)": round(confidence * 100, 2),
        "Cercospora_Leaf_Spot (%)": round(float(probabilities[0] * 100),2),
        "Common_Rust (%)": round(float(probabilities[1] * 100),2),
        "No Tumour (%)": round(float(probabilities[2] * 100),2),
        "Northern_Leaf_Blight (%)": round(float(probabilities[3] * 100),2),
        "Confidence assessment": prediction["status"]
    }


# ============================================================
# MAIN STREAMLIT INTERFACE
# ============================================================

st.title("🌽 Maize Check")
st.subheader("EfficientNetV2B0 Maize Image Classification & Grad-CAM++")

st.write(
    """
    Upload maize leaf images for AI-assisted classification
    into four categories: Cercospora_Leaf_Spot, Common_Rust,
    No Tumour and Northern_Leaf_Blight.
    """
)


st.info(
    """
    **Research prototype disclaimer:** This application is
    intended for experimental research and educational
    purposes. It must not replace professional assessment.
    """
)


# ============================================================
# SIDEBAR SETTINGS
# ============================================================

with st.sidebar:
    st.header("Inference settings")

    confidence_threshold = st.slider(
        "Classification confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=DEFAULT_CONFIDENCE_THRESHOLD,
        step=0.05
    )

    st.divider()

    st.markdown("### Classification categories")
    
    st.markdown(
        """
        - 🟣 Cercospora_Leaf_Spot
        - 🔵 Common_Rust
        - 🟢 No Tumour
        - 🟠 Northern_Leaf_Blight
        """
    )

    st.divider()
    st.caption("Model: EfficientNetV2B0 (.h5)")
    st.caption(f"Input size: {IMAGE_SIZE} × {IMAGE_SIZE}")
    st.caption(f"Preprocessing: {INPUT_NORMALIZATION}")


# ============================================================
# LOAD MODEL AND CLASS NAMES
# ============================================================

try:
    model = load_classifier()
    class_names = load_class_names()
    st.success("EfficientNetV2B0 .h5 model loaded successfully.")
except Exception as error:
    st.error("The classification model could not be loaded.")
    st.exception(error)
    st.stop()


# ============================================================
# IMAGE UPLOAD
# ============================================================

st.subheader("Upload Maize image(s)")

uploaded_files = st.file_uploader(
    "Select one or multiple Maize images",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    accept_multiple_files=True,
    help="Upload a single Maize image or multiple images for batch classification."
)


# ============================================================
# IMAGE PROCESSING
# ============================================================

if uploaded_files:
    valid_files = [
        file for file in uploaded_files
        if Path(file.name).suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not valid_files:
        st.warning("No supported image files were found.")
    else:
        st.write(f"Images queued: **{len(valid_files)}**")

        if st.button("Run classification & Grad-CAM++", type="primary", use_container_width=True):
            summaries = []
            progress = st.progress(0)
            status = st.empty()

            for index, uploaded_file in enumerate(valid_files):
                status.write(
                    f"Processing image {index + 1} of {len(valid_files)}: {uploaded_file.name}"
                )

                try:
                    uploaded_file.seek(0)
                    image = Image.open(uploaded_file).convert("RGB")

                    with st.container(border=True):
                        summary = process_one_image(
                            image=image,
                            image_name=uploaded_file.name,
                            model=model,
                            class_names=class_names,
                            confidence_threshold=confidence_threshold
                        )
                        summaries.append(summary)

                except Exception as error:
                    st.error(f"Could not process {uploaded_file.name}: {error}")
                    summaries.append({
                        "Image": uploaded_file.name,
                        "Status": f"Processing error: {error}",
                        "Predicted class": "",
                        "Confidence (%)": "",
                        "Cercospora_Leaf_Spot (%)": "",
                        "Common_Rust (%)": "",
                        "Healthy (%)": "",
                        "Northern_Leaf_Blight (%)": "",
                        "Confidence assessment": ""
                    })

                progress.progress((index + 1) / len(valid_files))

            status.success("Image processing completed.")

            
            # ------------------------------------------------
            # BATCH SUMMARY
            # ------------------------------------------------

            st.divider()
            st.subheader("Batch Classification Summary")

            # Convert processing results into a DataFrame
            summary_df = pd.DataFrame(summaries)

            # Display complete batch results
            st.dataframe(
                summary_df,
                use_container_width=True,
                hide_index=True
            )

            # ------------------------------------------------
            # BATCH PROCESSING STATISTICS
            # ------------------------------------------------

            total_images = len(summary_df)

            successful_results = summary_df[
                summary_df["Status"] == "Processed successfully"
            ]

            failed_results = summary_df[
                summary_df["Status"] != "Processed successfully"
            ]

            successful_count = len(successful_results)
            failed_count = len(failed_results)

            success_rate = (
                (successful_count / total_images) * 100
                if total_images > 0 else 0
            )

            st.markdown("#### Batch Processing Statistics")

            metric_cols = st.columns(4)

            with metric_cols[0]:
                st.metric(
                    "Total Images",
                    total_images
                )

            with metric_cols[1]:
                st.metric(
                    "Successfully Processed",
                    successful_count
                )

            with metric_cols[2]:
                st.metric(
                    "Processing Failures",
                    failed_count
                )

            with metric_cols[3]:
                st.metric(
                    "Success Rate",
                    f"{success_rate:.2f}%"
                )

            # ------------------------------------------------
            # PREDICTED CLASS DISTRIBUTION
            # ------------------------------------------------

            if not successful_results.empty:

                st.markdown("#### Predicted Class Distribution")

                class_distribution = (
                    successful_results["Predicted class"]
                    .value_counts()
                    .reindex(
                        ["Cercospora_Leaf_Spot","Common_Rust","Healthy","Northern_Leaf_Blight"],
                        fill_value=0
                    )
                )

                distribution_df = pd.DataFrame({
                    "Predicted Class": class_distribution.index,
                    "Number of Images": class_distribution.values
                })

                st.bar_chart(
                    distribution_df.set_index("Predicted Class")
                )

                st.dataframe(
                    distribution_df,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info(
                    "No images were successfully processed. "
                    "Class distribution is unavailable."
                )

            # ------------------------------------------------
            # FAILED IMAGE PROCESSING DETAILS
            # ------------------------------------------------

            if not failed_results.empty:

                with st.expander(
                    "View images with processing errors"
                ):

                    st.dataframe(
                        failed_results,
                        use_container_width=True,
                        hide_index=True
                    )

            # ------------------------------------------------
            # DOWNLOAD BATCH RESULTS (CSV)
            # ------------------------------------------------

            #st.markdown("#### Export Batch Results")

            #csv_data = summary_df.to_csv(
                #index=False
            #).encode("utf-8-sig")

            #st.download_button(
                #label="Download Batch Results (CSV)",
                #data=csv_data,
                #file_name="Maize_check_classification_results.csv",
                #mime="text/csv",
                #use_container_width=True
            #)

            #st.success(
                #f"Batch processing completed: "
                #f"{successful_count} of {total_images} images "
                #f"processed successfully."
            #)

            # ------------------------------------------------
            # DOWNLOAD BATCH RESULTS (TXT)
            # ------------------------------------------------

            st.markdown("#### Export Batch Results")

            # Format each row into individual key-value blocks
            txt_lines = []
            for _, row in summary_df.iterrows():
                for col in summary_df.columns:
                    txt_lines.append(f"{col}: {row[col]}")
                txt_lines.append("-" * 40)  # Separator between image instances

            txt_data = "\n".join(txt_lines).encode("utf-8")

            st.download_button(
                label="Download Batch Results (TXT)",
                data=txt_data,
                file_name="Maize_check_classification_results.txt",
                mime="text/plain",
                use_container_width=True
            )

            st.success(
                f"Batch processing completed: "
                f"{successful_count} of {total_images} images "
                f"processed successfully."
            )

else:
    st.caption("Upload one or more Maize images to begin classification.")