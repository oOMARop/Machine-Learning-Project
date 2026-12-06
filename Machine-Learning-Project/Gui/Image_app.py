import streamlit as st
import numpy as np
import joblib
import cv2

from PIL import Image
from pathlib import Path
from skimage.feature import hog
from skimage.color import rgb2gray


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

LR_MODEL_PATH = (
    BASE_DIR / "Images" / "model" /
    "logistic_regression_model.pkl"
)

LR_INFO_PATH = (
    BASE_DIR / "Images" / "model" /
    "preprocessing_info.pkl"
)

KNN_MODEL_PATH = (
    BASE_DIR / "Models" / "Images" / "knn" /
    "knn_model.pkl"
)

KNN_INFO_PATH = (
    BASE_DIR / "Models" / "Images" / "knn" /
    "knn_info.pkl"
)

KMEANS_MODEL_PATH = (
    BASE_DIR / "Models" / "Images" / "kmeans" /
    "kmeans_model.pkl"
)

KMEANS_INFO_PATH = (
    BASE_DIR / "Models" / "Images" / "kmeans" /
    "kmeans_info.pkl"
)


# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Flower Classification",
    page_icon="🌸",
    layout="centered"
)

st.title("🌸 Flower Classification System")

st.write(
    "Upload a flower image and select a machine "
    "learning model to predict its class."
)

st.divider()


# ==========================================
# 3. LOAD SAVED MODELS
# ==========================================

@st.cache_resource
def load_models():

    required_files = [
        LR_MODEL_PATH,
        LR_INFO_PATH,
        KNN_MODEL_PATH,
        KNN_INFO_PATH,
        KMEANS_MODEL_PATH,
        KMEANS_INFO_PATH
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing file: {file_path}"
            )

    lr_model = joblib.load(LR_MODEL_PATH)
    lr_info = joblib.load(LR_INFO_PATH)

    knn_model = joblib.load(KNN_MODEL_PATH)
    knn_info = joblib.load(KNN_INFO_PATH)

    kmeans_model = joblib.load(KMEANS_MODEL_PATH)
    kmeans_info = joblib.load(KMEANS_INFO_PATH)

    return (
        lr_model,
        lr_info,
        knn_model,
        knn_info,
        kmeans_model,
        kmeans_info
    )


# ==========================================
# 4. FEATURE EXTRACTION
# ==========================================
# These functions are the same as the ones in the
# image_classification notebook, so a new image gets
# exactly the same features the models were trained on.

IMAGE_SIZE = (64, 64)


def hog_one(img):
    # HOG: edges and shapes of the gray image
    gray = rgb2gray(img)

    return hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )


def color_one(img):
    # Color histogram in HSV (16 x 8 x 8 bins)
    img_uint8 = (img * 255).clip(0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV)

    hist = cv2.calcHist(
        [hsv], [0, 1, 2], None,
        [16, 8, 8],
        [0, 180, 0, 256, 0, 256]
    )

    cv2.normalize(hist, hist)

    return hist.flatten()


@st.cache_resource
def load_cnn():
    # Pretrained MobileNet used only as a fixed feature extractor
    from tensorflow.keras.applications import MobileNet

    return MobileNet(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(224, 224, 3)
    )


def extract_features(image, feature_name):

    image = image.convert("RGB")

    if feature_name == "cnn":
        from tensorflow.keras.applications.mobilenet import preprocess_input

        cnn = load_cnn()

        img224 = np.array(
            image.resize((224, 224)),
            dtype=np.float32
        )

        img224 = preprocess_input(img224)[None]

        return cnn.predict(img224, verbose=0)

    img64 = np.array(
        image.resize(IMAGE_SIZE)
    ).astype(np.float32) / 255.0

    if feature_name == "raw":
        return img64.reshape(1, -1)

    if feature_name == "hog":
        return hog_one(img64).reshape(1, -1)

    if feature_name == "color":
        return color_one(img64).reshape(1, -1)

    if feature_name == "hog_color":
        return np.hstack(
            [hog_one(img64), color_one(img64)]
        ).reshape(1, -1)

    raise ValueError(f"Unknown feature set: {feature_name}")


# ==========================================
# 5. LOAD MODELS
# ==========================================

try:

    (
        lr_model,
        lr_info,
        knn_model,
        knn_info,
        kmeans_model,
        kmeans_info
    ) = load_models()

    st.success("All three trained models loaded successfully!")

except Exception as e:

    st.error("Could not load the trained models.")
    st.exception(e)
    st.stop()


# The feature set that was chosen in the notebooks
feature_name = lr_info["feature_name"]

if (
    knn_info.get("feature_name") != feature_name
    or kmeans_info.get("feature_name") != feature_name
):
    st.warning(
        "The three models were not trained on the same features. "
        "Run the notebooks again in order: image_classification, "
        "knn, kmeans."
    )

st.caption(f"Features used by the models: {feature_name}")


# ==========================================
# 6. MODEL SELECTION
# ==========================================

st.subheader("Choose Classification Model")

model_choice = st.selectbox(
    "Select a model:",
    [
        "Logistic Regression",
        "KNN",
        "K-Means"
    ]
)


# ==========================================
# 7. IMAGE UPLOAD
# ==========================================

st.subheader("Upload Flower Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Flower Image",
        width=300
    )

    st.divider()

    if st.button("Predict Flower", type="primary"):

        try:

            with st.spinner("Extracting features..."):
                processed_image = extract_features(
                    image,
                    feature_name
                )

            st.subheader("Prediction Result")

            # ------------------------------
            # LOGISTIC REGRESSION
            # ------------------------------

            if model_choice == "Logistic Regression":

                prediction = lr_model.predict(
                    processed_image
                )[0]

                st.success(
                    f"Predicted Flower: {prediction}"
                )

                if hasattr(lr_model, "predict_proba"):

                    probabilities = lr_model.predict_proba(
                        processed_image
                    )[0]

                    confidence = np.max(probabilities) * 100

                    st.write(
                        f"Model probability for its prediction: "
                        f"{confidence:.2f}%"
                    )

            # ------------------------------
            # KNN
            # ------------------------------

            elif model_choice == "KNN":

                prediction = knn_model.predict(
                    processed_image
                )[0]

                st.success(
                    f"Predicted Flower: {prediction}"
                )

                if hasattr(knn_model, "predict_proba"):

                    probabilities = knn_model.predict_proba(
                        processed_image
                    )[0]

                    confidence = np.max(probabilities) * 100

                    st.write(
                        f"Model probability for its prediction: "
                        f"{confidence:.2f}%"
                    )

            # ------------------------------
            # K-MEANS
            # ------------------------------

            elif model_choice == "K-Means":

                cluster = int(
                    kmeans_model.predict(
                        processed_image
                    )[0]
                )

                mapping = kmeans_info["cluster_mapping"]

                prediction = mapping[cluster]

                st.success(
                    f"Predicted Flower: {prediction}"
                )

                st.info(
                    f"Assigned Cluster: {cluster}"
                )

            st.caption(
                "Prediction generated using the selected "
                "saved model. No model training was performed."
            )

        except Exception as e:

            st.error("Prediction failed.")
            st.exception(e)