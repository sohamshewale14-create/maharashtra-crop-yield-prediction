from pathlib import Path
import pickle

import joblib
import numpy as np
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "crop_yield_maharashtra.csv"
MODEL_PATH = APP_DIR / "crop_yield_model.pkl"

FEATURE_COLUMNS = [
    "District",
    "Crop",
    "Season",
    "Rainfall_mm",
    "Temperature_C",
    "Soil_Type",
    "Fertilizer_Used_kg_per_hectare",
    "Pesticide_Used_liters_per_hectare",
    "Area_Hectare",
]
TARGET_COLUMN = "Yield_Quintal_per_Hectare"
CATEGORICAL_COLUMNS = ["District", "Crop", "Season", "Soil_Type"]
NUMERIC_COLUMNS = [column for column in FEATURE_COLUMNS if column not in CATEGORICAL_COLUMNS]
LABELS = {
    "District": "जिल्हा (District)",
    "Crop": "पीक (Crop)",
    "Season": "हंगाम (Season)",
    "Soil_Type": "मातीचा प्रकार (Soil Type)",
    "Rainfall_mm": "पर्जन्यमान (मिमी)",
    "Temperature_C": "तापमान (°C)",
    "Fertilizer_Used_kg_per_hectare": "खत (किलो/हेक्टर)",
    "Pesticide_Used_liters_per_hectare": "कीटकनाशक (लिटर/हेक्टर)",
    "Area_Hectare": "क्षेत्रफळ (हेक्टर)",
}

st.set_page_config(
    page_title="महाराष्ट्र पीक उत्पादन | Prediction App",
    page_icon="🌾",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(135deg, #f5fbf2 0%, #edf7e9 100%); }
    .main .block-container { max-width: 1120px; padding-top: 2rem; }
    h1, h2, h3 { color: #215c35; }
    div[data-testid="stForm"] {
        background: rgba(255,255,255,.92); padding: 1.4rem;
        border: 1px solid #d5e8d2; border-radius: 16px;
    }
    div.stButton > button[kind="primaryFormSubmit"] {
        background: #287a3f; border-color: #287a3f; font-weight: 700;
        min-height: 3rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH.name}")
    data = pd.read_csv(DATA_PATH)
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_columns)}")
    if data.empty:
        raise ValueError("The dataset has no rows.")
    for column in NUMERIC_COLUMNS + [TARGET_COLUMN]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    return data


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH.name}")
    return joblib.load(MODEL_PATH)


st.sidebar.title("🌱 पीक उत्पादन अंदाज")
st.sidebar.write(
    "महाराष्ट्रातील जिल्हा, पीक, हंगाम, माती आणि शेतीविषयक माहितीवरून "
    "उत्पादनाचा अंदाज देणारे मशीन-लर्निंग अॅप."
)
st.sidebar.info(
    "हा अंदाज दिलेल्या CSV डेटावर प्रशिक्षित मॉडेलवर आधारित आहे. "
    "हवामान, पाणी, व्यवस्थापन आणि स्थानिक परिस्थितीनुसार प्रत्यक्ष उत्पादन बदलू शकते."
)

st.title("🌾 महाराष्ट्र पीक उत्पादन")
st.caption("Prediction App")
st.subheader("परिस्थितीनुसार पिकाचे संभाव्य उत्पादन (क्विंटल/हेक्टरमध्ये) ठरवा.")

try:
    dataset = load_dataset()
    model = load_model()
except (
    FileNotFoundError,
    ValueError,
    OSError,
    TypeError,
    ImportError,
    EOFError,
    pickle.UnpicklingError,
) as error:
    st.error(f"अॅप सुरू करताना समस्या आली: {error}")
    st.stop()

st.markdown("### 🧑‍🌾 इनपुट माहिती")
st.caption("डेटासेटमधील उपलब्ध जिल्हा, पीक, हंगाम आणि मातीचा प्रकार निवडा.")

with st.form("crop_yield_form"):
    col1, col2 = st.columns(2)
    form_values = {}

    for index, column in enumerate(FEATURE_COLUMNS):
        destination = col1 if index % 2 == 0 else col2
        with destination:
            if column in CATEGORICAL_COLUMNS:
                options = sorted(dataset[column].dropna().astype(str).unique().tolist())
                if not options:
                    st.error(f"{LABELS[column]} साठी डेटामध्ये पर्याय नाहीत.")
                    st.stop()
                form_values[column] = st.selectbox(LABELS[column], options, key=column)
            else:
                values = dataset[column].dropna()
                if values.empty:
                    st.error(f"{LABELS[column]} साठी डेटामध्ये संख्यात्मक मूल्ये नाहीत.")
                    st.stop()
                minimum = float(values.min())
                maximum = float(values.max())
                default = float(values.median())
                step = 0.1 if column == "Temperature_C" else 0.01
                form_values[column] = st.number_input(
                    LABELS[column],
                    min_value=minimum,
                    max_value=maximum,
                    value=default,
                    step=step,
                    format="%.2f",
                    key=column,
                )

    submitted = st.form_submit_button(
        "🌱 उत्पादनाचा अंदाज लावा (Predict Crop Yield)",
        type="primary",
        use_container_width=True,
    )

if submitted:
    try:
        input_data = pd.DataFrame(
            [{column: form_values[column] for column in FEATURE_COLUMNS}],
            columns=FEATURE_COLUMNS,
        )
        for column in NUMERIC_COLUMNS:
            value = float(input_data.at[0, column])
            if not np.isfinite(value):
                raise ValueError(f"{LABELS[column]} साठी वैध संख्यात्मक मूल्य द्या.")
            low = float(dataset[column].min())
            high = float(dataset[column].max())
            if value < low or value > high:
                raise ValueError(
                    f"{LABELS[column]} चे मूल्य {low:.2f} ते {high:.2f} या डेटासेट मर्यादेत असावे."
                )
        prediction = float(model.predict(input_data)[0])
        if not np.isfinite(prediction):
            raise ValueError("मॉडेलने वैध अंदाज दिला नाही.")
        st.success(f"अंदाजित पीक उत्पादन: **{prediction:.2f} क्विंटल/हेक्टर**")
        st.metric("Estimated Crop Yield", f"{prediction:.2f} क्विंटल/हेक्टर")
        st.info(
            f"दिलेल्या परिस्थितीत या पिकाचे संभाव्य उत्पादन सुमारे "
            f"**{prediction:.2f} क्विंटल प्रति हेक्टर** असू शकते."
        )
    except (ValueError, TypeError, KeyError) as error:
        st.error(f"अंदाज काढता आला नाही: {error}")
    except (AttributeError, RuntimeError) as error:
        st.error(f"अंदाज काढताना अनपेक्षित त्रुटी आली: {error}")
