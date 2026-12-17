import re
import json
import time
import hashlib
import html
import joblib
import torch
import numpy as np
import streamlit as st

from pathlib import Path
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import normalize
from transformers import AutoTokenizer
from adapters import AutoAdapterModel
from document_extraction import extract_document


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="PaperTrack",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent

TRACK_NAMES = {
    0: "Algorithms",
    1: "NLP and Artificial Intelligence",
    2: "Systems and Infrastructure",
    3: "Computer Vision"
}

TRACK_DESCRIPTIONS = {
    0: (
        "Research related to algorithms, data structures, "
        "optimization, computational theory and complexity."
    ),
    1: (
        "Research related to natural language processing, "
        "artificial intelligence, machine learning "
        "and intelligent systems."
    ),
    2: (
        "Research related to computer systems, networking, "
        "security, distributed computing and infrastructure."
    ),
    3: (
        "Research related to image processing, object "
        "detection, visual recognition and computer vision."
    )
}


# ==================================================
# 2. HTML RENDERING
# ==================================================

def render_html(content):

    content = "\n".join(
        line.strip()
        for line in content.strip().splitlines()
    )

    st.markdown(
        content,
        unsafe_allow_html=True
    )


# ==================================================
# 3. CUSTOM CSS
# ==================================================

render_html("""
<style>

:root {
    --primary: #8064C9;
    --primary-dark: #6549AE;
    --lavender: #ECE7F8;
    --background: #F6F3FB;
    --white: #FFFFFF;
    --text: #292536;
    --muted: #777380;
    --border: #DED7ED;
    --green: #348564;
    --green-bg: #EAF6EF;
}

/* Main background */

.stApp {
    background-color: #F6F3FB;
    color: #292536;
}

[data-testid="stAppViewContainer"] {
    background-color: #F6F3FB;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbar"] {
    display: none;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

/* Compact page layout */

.block-container {
    max-width: 1500px !important;
    padding-top: 0.8rem !important;
    padding-bottom: 2rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
}

[data-testid="stVerticalBlock"] {
    gap: 0.65rem;
}

/* Navigation */

.papertrack-nav {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #FFFFFF;
    border: 1px solid #DED7ED;
    border-radius: 18px;
    padding: 17px 28px;
    margin-bottom: 12px;
}

.papertrack-brand {
    font-size: 27px;
    font-weight: 800;
    letter-spacing: -1px;
    color: #292536;
}

.papertrack-brand span {
    color: #8064C9;
}

.nav-links {
    display: flex;
    align-items: center;
    gap: 28px;
}

.nav-links a {
    color: #625C70 !important;
    font-size: 15px;
    font-weight: 600;
    text-decoration: none !important;
}

.nav-links a:hover {
    color: #8064C9 !important;
}

/* Hero section */

.hero-section {
    text-align: center;
    padding: 12px 15px 0px;
}

.hero-tag {
    display: inline-block;
    background: #ECE7F8;
    color: #7256B8;
    padding: 6px 15px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin-bottom: 10px;
}

.hero-title {
    font-size: clamp(27px, 3.3vw, 44px);
    font-weight: 800;
    line-height: 1.15;
    letter-spacing: -1.4px;
    color: #292536;
    margin-bottom: 10px;
}

.hero-description {
    font-size: 16px;
    color: #777380;
    line-height: 1.6;
    max-width: 950px;
    margin: 0 auto;
}

/* Model status */

.model-status {
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 9px;
    color: #348564;
    font-size: 14px;
    margin: 0px 0px 6px;
}

.status-dot {
    width: 9px;
    height: 9px;
    background: #348564;
    border-radius: 50%;
    display: inline-block;
}

/* Input method selector */

[data-testid="stRadio"] {
    width: fit-content;
    background: #ECE7F8;
    border-radius: 15px;
    padding: 10px 18px;
    margin: 0 auto;
}

[data-testid="stRadio"] label {
    color: #292536 !important;
    font-weight: 500;
}

[data-testid="stRadio"] p {
    color: #292536 !important;
}

[data-testid="stRadio"] div[role="radiogroup"] {
    gap: 15px;
}

/* Workflow indicator */

.workflow {
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 13px;
    padding: 8px 0;
    margin: 0;
}

.workflow-step {
    display: flex;
    align-items: center;
    gap: 7px;
    color: #85808D;
    font-size: 14px;
}

.step-number {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 31px;
    height: 31px;
    border-radius: 50%;
    background: #ECE7F8;
    color: #8064C9;
    font-size: 13px;
    font-weight: 700;
}

.workflow-step.active {
    color: #7256B8;
    font-weight: 700;
}

.workflow-step.active .step-number {
    background: #8064C9;
    color: #FFFFFF;
}

.workflow-step.completed {
    color: #348564;
    font-weight: 600;
}

.workflow-step.completed .step-number {
    background: #E1F1E8;
    color: #348564;
}

.workflow-arrow {
    color: #A9A2B6;
    font-size: 16px;
}

/* Upload heading */

.upload-heading {
    text-align: center;
    margin: 0;
    padding: 4px 0 2px;
}

/* Upload icon background */

.upload-icon {
    width: 76px;
    height: 76px;
    border-radius: 22px;
    background: #ECE7F8;
    display: flex;
    justify-content: center;
    align-items: center;
    margin: 0 auto 13px;
}

/* Document icon built entirely with CSS */

.document-icon {
    position: relative;
    display: block;
    width: 32px;
    height: 41px;
    border: 2.8px solid #8064C9;
    border-radius: 5px;
    box-sizing: border-box;
}

/* Folded document corner */

.document-icon::before {
    content: "";
    position: absolute;
    top: -2.8px;
    right: -2.8px;
    width: 12px;
    height: 12px;
    background: #ECE7F8;
    border-left: 2.8px solid #8064C9;
    border-bottom: 2.8px solid #8064C9;
    box-sizing: border-box;
}

/* Upload arrow */

.document-arrow {
    display: block;
    position: absolute;
    width: 3px;
    height: 17px;
    background: #8064C9;
    border-radius: 3px;
    left: 50%;
    bottom: 5px;
    transform: translateX(-50%);
}

.document-arrow::before {
    content: "";
    position: absolute;
    width: 10px;
    height: 10px;
    border-top: 3px solid #8064C9;
    border-left: 3px solid #8064C9;
    transform: rotate(45deg);
    top: 0px;
    left: -3.5px;
}

.upload-title {
    color: #292536;
    font-size: 27px;
    font-weight: 800;
    margin-bottom: 7px;
}

.upload-description {
    color: #777380;
    font-size: 15px;
    margin-bottom: 5px;
}

/* File uploader */

[data-testid="stFileUploader"] {
    margin-top: 0px;
}

[data-testid="stFileUploaderDropzone"] {
    background: #FFFFFF !important;
    border: 2px dashed #C9BDE6 !important;
    border-radius: 19px !important;
    padding: 23px !important;
    min-height: 115px;
    transition: border-color 0.2s;
}

[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #8064C9 !important;
}

[data-testid="stFileUploaderDropzone"] small {
    color: #777380 !important;
}

/* Hide default cloud icon */

[data-testid="stFileUploaderDropzoneInstructions"] > svg {
    display: none !important;
}

/* Upload button */

[data-testid="stFileUploaderDropzone"] button {
    background: #8064C9 !important;
    border: 1px solid #8064C9 !important;
    color: #FFFFFF !important;
    border-radius: 12px !important;
    padding: 12px 25px !important;
    min-height: 52px !important;
    font-size: 16px !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}

/* Force every child of upload button to white */

[data-testid="stFileUploaderDropzone"] button *,
[data-testid="stFileUploaderDropzone"] button p,
[data-testid="stFileUploaderDropzone"] button span,
[data-testid="stFileUploaderDropzone"] button div {
    color: #FFFFFF !important;
    opacity: 1 !important;
}

[data-testid="stFileUploaderDropzone"] button svg {
    color: #FFFFFF !important;
    opacity: 1 !important;
}

[data-testid="stFileUploaderDropzone"] button:hover {
    background: #6549AE !important;
    border-color: #6549AE !important;
}

/* Uploaded file */

[data-testid="stFileUploaderFile"] {
    background: #FFFFFF !important;
    border-radius: 12px;
    padding: 10px;
    color: #292536 !important;
}

[data-testid="stFileUploaderFileName"] {
    color: #292536 !important;
}

.supported-formats {
    color: #85808D;
    font-size: 13px;
    margin-top: 3px;
}

/* Section headings */

.section-title {
    font-size: 23px;
    font-weight: 750;
    color: #292536;
    margin: 10px 0 5px;
}

.section-description {
    font-size: 14px;
    color: #777380;
    margin-bottom: 8px;
}

/* Form */

[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid #DED7ED;
    border-radius: 18px;
    padding: 23px;
}

[data-testid="stWidgetLabel"] p {
    color: #292536 !important;
    font-weight: 600;
    font-size: 15px;
}

[data-testid="stTextInput"] input {
    background: #FAF8FD !important;
    color: #292536 !important;
    border-radius: 10px;
    caret-color: #8064C9;
}

[data-testid="stTextArea"] textarea {
    background: #FAF8FD !important;
    color: #292536 !important;
    border-radius: 10px;
    line-height: 1.6;
    caret-color: #8064C9;
}

[data-testid="stTextInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder {
    color: #9A94A4 !important;
}

[data-baseweb="input"],
[data-baseweb="textarea"] {
    background: #FAF8FD !important;
    border-color: #DED7ED !important;
}

/* Primary buttons */

[data-testid="stFormSubmitButton"] button,
button[kind="primary"] {
    background: #8064C9 !important;
    color: #FFFFFF !important;
    border: 1px solid #8064C9 !important;
    border-radius: 11px !important;
    min-height: 48px;
    font-weight: 700;
}

[data-testid="stFormSubmitButton"] button *,
button[kind="primary"] * {
    color: #FFFFFF !important;
    opacity: 1 !important;
}

[data-testid="stFormSubmitButton"] button:hover,
button[kind="primary"]:hover {
    background: #6549AE !important;
}

/* Secondary buttons */

button[kind="secondary"] {
    background: #FFFFFF;
    color: #8064C9;
    border: 1px solid #D7CDEA;
    border-radius: 10px;
    font-weight: 600;
}

/* Successful extraction */

.extraction-success {
    display: flex;
    align-items: center;
    gap: 10px;
    background: #EAF6EF;
    border: 1px solid #CBE8D7;
    color: #348564;
    border-radius: 12px;
    padding: 13px 17px;
    font-size: 14px;
    font-weight: 500;
}

/* Classification result */

.result-card {
    background: #FFFFFF;
    border: 1px solid #DED7ED;
    border-radius: 20px;
    padding: 25px;
    margin-top: 8px;
}

/* Green classification completed box */

.classification-completed {
    display: flex;
    align-items: center;
    gap: 11px;
    background: #EAF6EF;
    border: 1px solid #CBE8D7;
    border-radius: 12px;
    padding: 14px 18px;
    color: #348564;
    font-size: 15px;
    font-weight: 600;
    margin-bottom: 23px;
}

.success-check {
    display: inline-flex;
    justify-content: center;
    align-items: center;
    background: #348564;
    color: #FFFFFF;
    width: 23px;
    height: 23px;
    border-radius: 50%;
    font-size: 15px;
    font-weight: 700;
}

.result-label {
    font-size: 12px;
    font-weight: 800;
    color: #85808D;
    letter-spacing: 1.3px;
    text-transform: uppercase;
    margin-bottom: 7px;
}

.result-track {
    color: #7256B8;
    font-size: clamp(24px, 3vw, 34px);
    font-weight: 800;
    line-height: 1.2;
    margin-bottom: 12px;
}

.result-description {
    color: #777380;
    font-size: 15px;
    line-height: 1.6;
    margin-bottom: 20px;
}

/* Result metrics */

.result-metrics {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 13px;
}

.metric-card {
    background: #F6F3FB;
    border: 1px solid #E7E0F2;
    border-radius: 12px;
    padding: 16px;
}

.metric-label {
    color: #777380;
    font-size: 13px;
    margin-bottom: 5px;
}

.metric-value {
    color: #292536;
    font-size: 25px;
    font-weight: 750;
}

/* Human review notice */

.review-notice {
    background: #F0ECFA;
    border-left: 4px solid #8064C9;
    border-radius: 8px;
    color: #62557D;
    font-size: 14px;
    line-height: 1.6;
    padding: 14px 17px;
    margin-top: 17px;
}

/* Track cards */

.tracks-heading {
    text-align: center;
    font-size: 27px;
    font-weight: 800;
    color: #292536;
    margin-top: 30px;
    margin-bottom: 7px;
}

.tracks-subtitle {
    text-align: center;
    color: #777380;
    font-size: 14px;
    margin-bottom: 20px;
}

.track-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 15px;
}

.track-card {
    background: #FFFFFF;
    border: 1px solid #DED7ED;
    border-radius: 16px;
    padding: 20px;
    height: 100%;
}

.track-icon {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    background: #ECE7F8;
    color: #8064C9;
    display: flex;
    justify-content: center;
    align-items: center;
    font-size: 21px;
    font-weight: 700;
    margin-bottom: 13px;
}

.track-title {
    font-size: 16px;
    font-weight: 750;
    color: #292536;
    margin-bottom: 8px;
}

.track-description {
    color: #777380;
    font-size: 13px;
    line-height: 1.6;
}

/* About section */

.about-card {
    background: #FFFFFF;
    border: 1px solid #DED7ED;
    border-radius: 18px;
    padding: 23px;
    margin-top: 15px;
}

.about-title {
    font-size: 22px;
    font-weight: 750;
    color: #292536;
    margin-bottom: 10px;
}

.about-description {
    color: #777380;
    font-size: 14px;
    line-height: 1.7;
}

.about-metrics {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 13px;
    margin-top: 18px;
}

/* Expanders */

[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #DED7ED;
    border-radius: 12px;
}

[data-testid="stExpander"] summary {
    color: #292536 !important;
}

[data-testid="stExpander"] p,
[data-testid="stExpander"] li {
    color: #625C70 !important;
}

/* Captions and metrics */

[data-testid="stCaptionContainer"] p {
    color: #777380 !important;
}

[data-testid="stMetricLabel"] p {
    color: #777380 !important;
}

[data-testid="stMetricValue"] {
    color: #292536 !important;
}

/* Footer */

.papertrack-footer {
    text-align: center;
    border-top: 1px solid #DED7ED;
    color: #85808D;
    font-size: 13px;
    padding: 20px 10px;
    margin-top: 30px;
}

/* Responsive layout */

@media (max-width: 900px) {

    .track-grid {
        grid-template-columns: repeat(2, 1fr);
    }

    .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }

    .hero-title {
        font-size: 33px;
    }

}

@media (max-width: 600px) {

    .papertrack-nav {
        padding: 13px 16px;
    }

    .papertrack-brand {
        font-size: 23px;
    }

    .nav-links {
        gap: 10px;
    }

    .nav-links a {
        font-size: 12px;
    }

    .hero-title {
        font-size: 28px;
    }

    .hero-description {
        font-size: 14px;
    }

    .upload-title {
        font-size: 23px;
    }

    .track-grid {
        grid-template-columns: 1fr;
    }

    .about-metrics {
        grid-template-columns: 1fr;
    }

    .workflow {
        gap: 7px;
    }

    .workflow-step {
        font-size: 12px;
    }

    .result-card {
        padding: 18px;
    }

}

</style>
""")


# ==================================================
# 4. FILE INTEGRITY VERIFICATION
# ==================================================

def file_sha256(filename):

    return hashlib.sha256(
        (BASE_DIR / filename).read_bytes()
    ).hexdigest()


# ==================================================
# 5. LOAD CLASSIFICATION RESOURCES
# ==================================================

@st.cache_resource(show_spinner=False)
def load_resources():

    with open(
        BASE_DIR / "final_experiment_config.json",
        "r",
        encoding="utf-8"
    ) as file:

        config = json.load(file)

    with open(
        BASE_DIR / "final_feature_manifest.json",
        "r",
        encoding="utf-8"
    ) as file:

        feature_manifest = json.load(file)

    with open(
        BASE_DIR / "final_model_manifest.json",
        "r",
        encoding="utf-8"
    ) as file:

        model_manifest = json.load(file)

    # Verify configuration integrity.

    config_hash = file_sha256(
        "final_experiment_config.json"
    )

    if config_hash != model_manifest[
        "final_experiment_config_sha256"
    ]:

        raise ValueError(
            "Final experiment configuration mismatch."
        )

    if config_hash != feature_manifest[
        "final_experiment_config_sha256"
    ]:

        raise ValueError(
            "Feature configuration mismatch."
        )

    if file_sha256(
        "final_feature_manifest.json"
    ) != model_manifest[
        "final_feature_manifest_sha256"
    ]:

        raise ValueError(
            "Feature manifest mismatch."
        )

    vectorizer_filename = (
        "final_tfidf_vectorizer.pkl"
    )

    classifier_filename = (
        "final_hybrid_svm_model.pkl"
    )

    # Verify vectorizer integrity.

    if file_sha256(
        vectorizer_filename
    ) != feature_manifest[
        "feature_files"
    ][vectorizer_filename]:

        raise ValueError(
            "TF-IDF vectorizer integrity check failed."
        )

    # Verify classifier integrity.

    if file_sha256(
        classifier_filename
    ) != model_manifest[
        "model_files"
    ][classifier_filename]:

        raise ValueError(
            "Classifier integrity check failed."
        )

    # IMPORTANT:
    # Models were saved using joblib.
    # Do not replace this with pickle.load().

    vectorizer = joblib.load(
        BASE_DIR / vectorizer_filename
    )

    classifier = joblib.load(
        BASE_DIR / classifier_filename
    )

    # CPU configuration.

    torch.set_num_threads(6)

    device = torch.device("cpu")

    # Load SPECTER2.

    tokenizer = AutoTokenizer.from_pretrained(
        config["specter2"]["base_model"]
    )

    specter_model = AutoAdapterModel.from_pretrained(
        config["specter2"]["base_model"]
    )

    specter_model.load_adapter(
        config["specter2"]["adapter"],
        source="hf",
        load_as="classification",
        set_active=True
    )

    specter_model.set_active_adapters(
        "classification"
    )

    specter_model.to(device)

    specter_model.eval()

    # Verify active adapter.

    active_adapters = specter_model.active_adapters

    if (
        active_adapters is None
        or "classification"
        not in active_adapters.flatten()
    ):

        raise ValueError(
            "SPECTER2 classification adapter is not active."
        )

    # Verify feature dimensions.

    if len(vectorizer.vocabulary_) != 5000:

        raise ValueError(
            "Unexpected TF-IDF vocabulary size."
        )

    if classifier.n_features_in_ != 5768:

        raise ValueError(
            "Unexpected classifier feature dimensions."
        )

    if set(classifier.classes_) != {0, 1, 2, 3}:

        raise ValueError(
            "Unexpected classification labels."
        )

    return {
        "config": config,
        "vectorizer": vectorizer,
        "classifier": classifier,
        "tokenizer": tokenizer,
        "specter_model": specter_model,
        "device": device
    }


# ==================================================
# 6. TEXT PREPROCESSING
# ==================================================

def preprocess_text(text):

    text = text.lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ==================================================
# 7. TF-IDF FEATURE EXTRACTION
# ==================================================

def extract_tfidf_features(
    title,
    abstract,
    vectorizer
):

    combined_text = title + " " + abstract

    cleaned_text = preprocess_text(
        combined_text
    )

    tfidf_features = vectorizer.transform(
        [cleaned_text]
    ).astype(np.float32)

    tfidf_features = normalize(
        tfidf_features,
        norm="l2",
        copy=False
    )

    return tfidf_features


# ==================================================
# 8. SPECTER2 FEATURE EXTRACTION
# ==================================================

def extract_specter2_features(
    title,
    abstract,
    tokenizer,
    specter_model,
    device,
    max_length
):

    combined_text = (
        title
        + tokenizer.sep_token
        + abstract
    )

    encoded_input = tokenizer(
        [combined_text],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )

    encoded_input = {
        key: value.to(device)
        for key, value in encoded_input.items()
    }

    with torch.inference_mode():

        outputs = specter_model(
            **encoded_input
        )

        embeddings = (
            outputs.last_hidden_state[:, 0, :]
            .cpu()
            .numpy()
            .astype(np.float32)
        )

    embeddings = normalize(
        embeddings,
        norm="l2",
        copy=False
    )

    return embeddings


# ==================================================
# 9. HYBRID FEATURE FUSION
# ==================================================

def create_hybrid_features(
    tfidf_features,
    specter2_features,
    config
):

    hybrid_config = config[
        "models"
    ]["hybrid_svm"]

    tfidf_weight = float(
        hybrid_config["tfidf_weight"]
    )

    specter2_weight = float(
        hybrid_config["specter2_weight"]
    )

    weighted_tfidf = (
        tfidf_features * tfidf_weight
    )

    weighted_specter2 = csr_matrix(
        specter2_features * specter2_weight
    )

    hybrid_features = hstack(
        [
            weighted_tfidf,
            weighted_specter2
        ],
        format="csr",
        dtype=np.float32
    )

    hybrid_features.eliminate_zeros()

    hybrid_features = normalize(
        hybrid_features,
        norm="l2",
        copy=False
    )

    if hybrid_features.shape != (1, 5768):

        raise ValueError(
            "Invalid hybrid feature dimensions."
        )

    if not np.isfinite(
        hybrid_features.data
    ).all():

        raise ValueError(
            "Invalid values in hybrid features."
        )

    return hybrid_features


# ==================================================
# 10. CLASSIFICATION
# ==================================================

def classify_paper(
    title,
    abstract,
    resources
):

    start_time = time.perf_counter()

    config = resources["config"]

    tfidf_features = extract_tfidf_features(
        title,
        abstract,
        resources["vectorizer"]
    )

    specter2_features = extract_specter2_features(
        title,
        abstract,
        resources["tokenizer"],
        resources["specter_model"],
        resources["device"],
        config["specter2"]["max_length"]
    )

    hybrid_features = create_hybrid_features(
        tfidf_features,
        specter2_features,
        config
    )

    predicted_label = int(
        resources["classifier"].predict(
            hybrid_features
        )[0]
    )

    processing_time = (
        time.perf_counter() - start_time
    )

    return {
        "predicted_label": predicted_label,

        "predicted_track": TRACK_NAMES[
            predicted_label
        ],

        "description": TRACK_DESCRIPTIONS[
            predicted_label
        ],

        "processing_time": processing_time,

        "feature_dimensions": (
            hybrid_features.shape[1]
        ),

        "lexical_features_found": (
            tfidf_features.nnz > 0
        )
    }


# ==================================================
# 11. SESSION STATE FUNCTIONS
# ==================================================

def clear_classification():

    st.session_state.pop(
        "classification_result",
        None
    )

    st.session_state.pop(
        "classification_error",
        None
    )


def reset_application():

    keys_to_remove = [
        "document_identity",
        "document_result",
        "document_error",
        "upload_title",
        "upload_abstract",
        "manual_title",
        "manual_abstract",
        "classification_result",
        "classification_error",
        "input_method"
    ]

    for key in keys_to_remove:

        st.session_state.pop(
            key,
            None
        )

    st.session_state["upload_version"] = (
        st.session_state.get(
            "upload_version",
            0
        ) + 1
    )


def validate_input(title, abstract):

    if not title and not abstract:

        return (
            "Please enter the research paper "
            "title and abstract."
        )

    if not title:

        return (
            "Please enter the research paper title."
        )

    if not abstract:

        return (
            "Please enter the research paper abstract."
        )

    if not preprocess_text(title):

        return (
            "Please enter a valid research paper title."
        )

    if not preprocess_text(abstract):

        return (
            "Please enter a valid research paper abstract."
        )

    return None


# ==================================================
# 12. WORKFLOW INDICATOR
# ==================================================

def render_workflow(current_step):

    step_names = [
        "Input",
        "Review",
        "Classify"
    ]

    elements = []

    for index, name in enumerate(
        step_names,
        start=1
    ):

        if index < current_step:

            step_class = "completed"
            step_number = "✓"

        elif index == current_step:

            step_class = "active"
            step_number = str(index)

        else:

            step_class = ""
            step_number = str(index)

        elements.append(
            f"""
            <div class="workflow-step {step_class}">
                <span class="step-number">
                    {step_number}
                </span>
                <span>{name}</span>
            </div>
            """
        )

        if index < len(step_names):

            elements.append(
                """
                <span class="workflow-arrow">→</span>
                """
            )

    render_html(
        '<div class="workflow">'
        + "".join(elements)
        + "</div>"
    )


# ==================================================
# 13. UPLOAD HEADING
# ==================================================

def render_upload_heading():

    # CSS document icon.
    # No SVG or external icon library required.

    render_html("""
    <div class="upload-heading">

        <div class="upload-icon">

            <span class="document-icon">
                <span class="document-arrow"></span>
            </span>

        </div>

        <div class="upload-title">
            Select PDF or Word file
        </div>

        <div class="upload-description">
            Upload your research paper to automatically
            extract its title and abstract.
        </div>

    </div>
    """)


# ==================================================
# 14. CLASSIFICATION RESULT DISPLAY
# ==================================================

def render_classification_result(result):

    track = html.escape(
        result["predicted_track"]
    )

    description = html.escape(
        result["description"]
    )

    processing_time = (
        result["processing_time"]
    )

    dimensions = (
        result["feature_dimensions"]
    )

    render_html(f"""
    <div class="section-title">
        Classification Result
    </div>

    <div class="result-card">

        <div class="classification-completed">

            <span class="success-check">✓</span>

            Classification completed

        </div>

        <div class="result-label">
            Suggested Research Track
        </div>

        <div class="result-track">
            {track}
        </div>

        <div class="result-description">
            {description}
        </div>

        <div class="result-metrics">

            <div class="metric-card">

                <div class="metric-label">
                    Processing Time
                </div>

                <div class="metric-value">
                    {processing_time:.3f}s
                </div>

            </div>

            <div class="metric-card">

                <div class="metric-label">
                    Feature Dimensions
                </div>

                <div class="metric-value">
                    {dimensions:,}
                </div>

            </div>

        </div>

        <div class="review-notice">

            <strong>Human review recommended</strong>

            <br>

            This output is a track suggestion,
            not a final assignment.
            Conference organizers should review
            the recommendation, especially for
            interdisciplinary papers.

        </div>

    </div>
    """)

    if not result["lexical_features_found"]:

        st.warning(
            "No matching TF-IDF vocabulary was found. "
            "Please review the recommendation carefully."
        )

    with st.expander(
        "Classification Method",
        expanded=False
    ):

        st.markdown("""
        The proposed system combines lexical and semantic
        features using a hybrid classification approach.

        - **TF-IDF:** 5,000 lexical features.
        - **SPECTER2:** 768 semantic embedding dimensions.
        - **Feature weights:** TF-IDF = 1.0,
          SPECTER2 = 0.5.
        - **Feature fusion:** Weighted concatenation.
        - **Normalization:** Separate L2 normalization
          followed by final L2 normalization.
        - **Classifier:** Linear Support Vector Machine.
        - **Total feature dimensions:** 5,768.
        """)


# ==================================================
# 15. NAVIGATION AND HERO
# ==================================================

render_html("""
<div class="papertrack-nav">

    <div class="papertrack-brand">
        ▤ Paper<span>Track</span>
    </div>

    <div class="nav-links">

        <a href="#research-tracks">
            Research Tracks
        </a>

        <a href="#about-system">
            About
        </a>

    </div>

</div>

<div class="hero-section">

    <div class="hero-tag">
        AI-POWERED RESEARCH TOOL
    </div>

    <div class="hero-title">
        Research Paper Track Classification
    </div>

    <div class="hero-description">
        Find the most suitable research track for your paper.
        Upload a document or enter its title and abstract
        manually.
    </div>

</div>
""")


# ==================================================
# 16. INITIALIZE CLASSIFICATION MODEL
# ==================================================

try:

    with st.spinner(
        "Initializing classification model..."
    ):

        resources = load_resources()

    render_html("""
    <div class="model-status">

        <span class="status-dot"></span>

        Classification model ready

    </div>
    """)

except Exception as error:

    st.error(
        "Unable to initialize the classification model."
    )

    st.exception(error)

    st.stop()


# ==================================================
# 17. INITIALIZE SESSION STATE
# ==================================================

if "upload_version" not in st.session_state:

    st.session_state["upload_version"] = 0


# ==================================================
# 18. MAIN INPUT SECTION
# ==================================================

left, main, right = st.columns(
    [0.08, 1, 0.08]
)

with main:

    input_method = st.radio(
        "Choose Input Method",
        [
            "Upload Document",
            "Manual Input"
        ],
        horizontal=True,
        key="input_method",
        on_change=clear_classification,
        label_visibility="collapsed"
    )

    workflow_placeholder = st.empty()

    show_form = True

    current_step = 1

    # ==============================================
    # 18.1 DOCUMENT UPLOAD
    # ==============================================

    if input_method == "Upload Document":

        render_upload_heading()

        uploaded_file = st.file_uploader(
            "Upload Research Paper",
            type=["pdf", "docx"],
            key=(
                "document_uploader_"
                + str(
                    st.session_state["upload_version"]
                )
            ),
            label_visibility="collapsed",
            help=(
                "Upload a text-based PDF or DOCX file. "
                "Maximum supported file size: 20 MB."
            )
        )

        render_html("""
        <div class="supported-formats">
            Supported formats: PDF and DOCX
            · Maximum 20 MB
        </div>
        """)

        # No document selected.

        if uploaded_file is None:

            st.session_state.pop(
                "document_identity",
                None
            )

            st.session_state.pop(
                "document_result",
                None
            )

            st.session_state.pop(
                "document_error",
                None
            )

            clear_classification()

            show_form = False

            current_step = 1

        # File size validation.

        elif uploaded_file.size > 20 * 1024 * 1024:

            st.error(
                "Please upload a document "
                "no larger than 20 MB."
            )

            clear_classification()

            show_form = False

            current_step = 1

        else:

            current_step = 2

            file_bytes = uploaded_file.getvalue()

            document_identity = (
                uploaded_file.name,
                hashlib.sha256(
                    file_bytes
                ).hexdigest()
            )

            # Extract only when a new document is uploaded.

            if st.session_state.get(
                "document_identity"
            ) != document_identity:

                clear_classification()

                st.session_state[
                    "document_identity"
                ] = document_identity

                st.session_state[
                    "document_result"
                ] = None

                st.session_state[
                    "document_error"
                ] = None

                st.session_state[
                    "upload_title"
                ] = ""

                st.session_state[
                    "upload_abstract"
                ] = ""

                try:

                    with st.spinner(
                        "Extracting title and abstract..."
                    ):

                        extraction_start = (
                            time.perf_counter()
                        )

                        extracted = extract_document(
                            file_bytes,
                            uploaded_file.name
                        )

                        extracted["extraction_time"] = (
                            time.perf_counter()
                            - extraction_start
                        )

                    st.session_state[
                        "document_result"
                    ] = extracted

                    st.session_state[
                        "upload_title"
                    ] = extracted.get(
                        "title",
                        ""
                    )

                    st.session_state[
                        "upload_abstract"
                    ] = extracted.get(
                        "abstract",
                        ""
                    )

                except Exception as error:

                    st.session_state[
                        "document_error"
                    ] = str(error)

            extracted = st.session_state.get(
                "document_result"
            )

            document_error = st.session_state.get(
                "document_error"
            )

            # Display extraction results.

            if extracted is not None:

                filename = uploaded_file.name

                file_type = extracted.get(
                    "file_type",
                    ""
                )

                st.caption(
                    f"File: {filename} | "
                    f"Format: {file_type}"
                )

                extraction_time = extracted.get(
                    "extraction_time",
                    0
                )

                st.metric(
                    "Document Extraction Time",
                    f"{extraction_time:.3f}s"
                )

                if extracted.get(
                    "extraction_success",
                    False
                ):

                    render_html("""
                    <div class="extraction-success">

                        <span class="success-check">✓</span>

                        Title and abstract detected.
                        Please verify both fields.

                    </div>
                    """)

                else:

                    st.warning(
                        "Extraction incomplete. "
                        "Please fill in the missing information."
                    )

                for warning in extracted.get(
                    "warnings",
                    []
                ):

                    st.warning(warning)

            elif document_error:

                st.error(
                    "Document extraction failed: "
                    + document_error
                )

                st.info(
                    "You can enter the title and abstract "
                    "manually using the fields below."
                )

            title_key = "upload_title"

            abstract_key = "upload_abstract"

    # ==============================================
    # 18.2 MANUAL INPUT
    # ==============================================

    else:

        st.session_state.pop(
            "document_identity",
            None
        )

        title_key = "manual_title"

        abstract_key = "manual_abstract"

        current_step = 2

        render_html("""
        <div class="upload-heading">

            <div class="upload-icon">

                <span style="
                    font-size: 35px;
                    color: #8064C9;
                    font-weight: 700;
                    line-height: 1;
                ">✎</span>

            </div>

            <div class="upload-title">
                Enter Research Paper Information
            </div>

            <div class="upload-description">
                Provide the title and abstract
                of your research paper.
            </div>

        </div>
        """)

    # ==============================================
    # 18.3 REVIEW AND CLASSIFICATION FORM
    # ==============================================

    if show_form:

        if input_method == "Upload Document":

            render_html("""
            <div class="section-title">
                Review Extracted Information
            </div>

            <div class="section-description">
                Review and edit the extracted title and
                abstract before classification.
            </div>
            """)

        else:

            render_html("""
            <div class="section-title">
                Research Paper Information
            </div>
            """)

        with st.form(
            "classification_form",
            clear_on_submit=False
        ):

            title = st.text_input(
                "Research Paper Title",
                placeholder=(
                    "Enter research paper title..."
                ),
                key=title_key
            )

            abstract = st.text_area(
                "Research Paper Abstract",
                placeholder=(
                    "Enter research paper abstract..."
                ),
                height=220,
                key=abstract_key
            )

            submitted = st.form_submit_button(
                "Classify Research Paper",
                type="primary",
                use_container_width=True
            )

        # ==========================================
        # 18.4 VALIDATE AND CLASSIFY
        # ==========================================

        if submitted:

            clear_classification()

            title = title.strip()

            abstract = abstract.strip()

            validation_error = validate_input(
                title,
                abstract
            )

            if validation_error:

                st.warning(
                    validation_error
                )

            else:

                try:

                    with st.spinner(
                        "Analyzing research paper..."
                    ):

                        result = classify_paper(
                            title,
                            abstract,
                            resources
                        )

                    st.session_state[
                        "classification_result"
                    ] = result

                except Exception as error:

                    st.session_state[
                        "classification_error"
                    ] = str(error)

        # ==========================================
        # 18.5 DISPLAY CLASSIFICATION RESULT
        # ==========================================

        classification_error = (
            st.session_state.get(
                "classification_error"
            )
        )

        if classification_error:

            st.error(
                "Classification failed: "
                + classification_error
            )

        result = st.session_state.get(
            "classification_result"
        )

        if result is not None:

            current_step = 3

            render_classification_result(
                result
            )

        st.button(
            "Start New Classification",
            on_click=reset_application,
            use_container_width=True
        )

    # Display workflow above the input section.

    with workflow_placeholder.container():

        render_workflow(
            current_step
        )


# ==================================================
# 19. RESEARCH TRACKS
# ==================================================

render_html("""
<div id="research-tracks">

    <div class="tracks-heading">
        Supported Research Tracks
    </div>

    <div class="tracks-subtitle">
        Classify research papers into four predefined
        computer science research tracks.
    </div>

    <div class="track-grid">

        <div class="track-card">

            <div class="track-icon">
                ∑
            </div>

            <div class="track-title">
                Algorithms
            </div>

            <div class="track-description">
                Algorithms, data structures, optimization,
                computational theory and complexity.
            </div>

        </div>

        <div class="track-card">

            <div class="track-icon">
                AI
            </div>

            <div class="track-title">
                NLP and Artificial Intelligence
            </div>

            <div class="track-description">
                Natural language processing,
                machine learning and intelligent systems.
            </div>

        </div>

        <div class="track-card">

            <div class="track-icon">
                ▦
            </div>

            <div class="track-title">
                Systems and Infrastructure
            </div>

            <div class="track-description">
                Computer systems, networking,
                distributed computing and security.
            </div>

        </div>

        <div class="track-card">

            <div class="track-icon">
                ◉
            </div>

            <div class="track-title">
                Computer Vision
            </div>

            <div class="track-description">
                Image processing, object detection,
                visual recognition and computer vision.
            </div>

        </div>

    </div>

</div>
""")


# ==================================================
# 20. ABOUT THE SYSTEM
# ==================================================

render_html("""
<div id="about-system" class="about-card">

    <div class="about-title">
        About PaperTrack
    </div>

    <div class="about-description">

        PaperTrack is an AI-powered research paper
        classification prototype developed for
        CSC649 Artificial Intelligence.

        The system combines TF-IDF lexical features
        and SPECTER2 semantic embeddings with a
        Linear Support Vector Machine to recommend
        suitable research tracks based on research
        paper titles and abstracts.

        It is designed to assist conference organizers
        in reviewing and categorizing research submissions.

    </div>

    <div class="about-metrics">

        <div class="metric-card">

            <div class="metric-label">
                Experimental Accuracy
            </div>

            <div class="metric-value">
                95.00%
            </div>

        </div>

        <div class="metric-card">

            <div class="metric-label">
                Experimental Macro F1
            </div>

            <div class="metric-value">
                95.02%
            </div>

        </div>

        <div class="metric-card">

            <div class="metric-label">
                Held-out Test Papers
            </div>

            <div class="metric-value">
                800
            </div>

        </div>

    </div>

    <div class="supported-formats">

        These values represent experimental evaluation
        results on the held-out arXiv dataset.
        They do not represent confidence scores for
        individual predictions.

    </div>

</div>
""")


# ==================================================
# 21. SYSTEM LIMITATIONS
# ==================================================

with st.expander(
    "System Limitations",
    expanded=False
):

    st.markdown("""
    - Supports four predefined computer science tracks.
    - Uses research paper titles and abstracts only.
    - Designed primarily for English research papers.
    - Document upload supports text-based PDF and DOCX only.
    - PDF extraction examines the first three pages.
    - Unusual layouts may cause incomplete or incorrect
      extraction.
    - Scanned PDFs and legacy DOC files are not supported.
    - Users should verify extracted titles and abstracts
      before classification.
    - SPECTER2 input is limited to 512 tokens.
    - Interdisciplinary papers may be misclassified.
    - Out-of-domain papers may still receive a track
      suggestion because this is a closed-set classifier.
    - Training labels are derived from an arXiv dataset
      rather than actual conference track assignments.
    - Experimental performance does not establish
      generalization to every conference or research domain.
    - The final track assignment should be reviewed
      by a conference organizer.
    """)


# ==================================================
# 22. FOOTER
# ==================================================

render_html("""
<div class="papertrack-footer">

    <strong>PaperTrack</strong>

    · Research Paper Track Classification System

    <br>

    CSC649 Artificial Intelligence · Group Project

</div>
""")