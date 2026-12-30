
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


# ==========================================
# THEME SELECTOR - TOP RIGHT
# ==========================================

header_left, header_right = st.columns([8, 2])

with header_right:
    dark_mode = st.toggle(
        "🌙 Dark Mode",
        value=st.session_state.get("dark_mode", False),
        key="dark_mode",
    )

if dark_mode:
    BG = "#101a16"
    CARD = "#1b2922"
    TEXT = "#e5eee7"
    MUTED = "#a5b7aa"
    GREEN = "#65c985"
    BORDER = "#304639"
    INPUT = "#223329"
else:
    BG = "#f3f8f1"
    CARD = "#ffffff"
    TEXT = "#243b2c"
    MUTED = "#718276"
    GREEN = "#287a3f"
    BORDER = "#dce9dc"
    INPUT = "#f8fbf7"


# ==========================================
# CUSTOM UI DESIGN
# ==========================================

st.markdown(
    f"""
    <style>

    .stApp {{
        background: {BG};
        color: {TEXT};
        transition: background 0.3s ease;
    }}

    .main .block-container {{
        max-width: 1180px;
        padding-top: 1rem;
        padding-bottom: 3rem;
    }}

    h1, h2, h3 {{
        color: {GREEN} !important;
        font-weight: 700 !important;
    }}

    p, label, .stMarkdown {{
        color: {TEXT};
    }}

    [data-testid="stSidebar"] {{
        background: {CARD};
        border-right: 1px solid {BORDER};
    }}

    [data-testid="stSidebar"] p {{
        color: {TEXT};
    }}

    [data-testid="stForm"] {{
        background: {CARD};
        padding: 2rem;
        border: 1px solid {BORDER};
        border-radius: 18px;
        box-shadow: 0 5px 20px rgba(0,0,0,0.04);
    }}

    [data-testid="stForm"] label {{
        font-weight: 600;
        color: {TEXT} !important;
    }}

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {{
        background: {INPUT};
        border-color: {BORDER};
        border-radius: 9px;
    }}

    div[data-baseweb="select"] *,
    div[data-baseweb="input"] input {{
        color: {TEXT} !important;
    }}

    div.stButton > button,
    div[data-testid="stFormSubmitButton"] > button {{
        background: {GREEN};
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 700;
        min-height: 3.2rem;
        transition: all 0.2s ease;
    }}

    div[data-testid="stFormSubmitButton"] > button:hover {{
        background: #1e6334;
        color: white;
        transform: translateY(-2px);
        box-shadow: 0 5px 14px rgba(40,122,63,0.2);
    }}

    [data-testid="stMetric"] {{
        background: {CARD};
        border: 1px solid {BORDER};
        padding: 20px;
        border-radius: 14px;
    }}

    [data-testid="stMetricLabel"] {{
        color: {MUTED} !important;
    }}

    [data-testid="stMetricValue"] {{
        color: {GREEN} !important;
        font-weight: 800;
    }}

    [data-testid="stAlert"] {{
        border-radius: 12px;
    }}

    .hero {{
        background: linear-gradient(120deg, #1c6335, #399454);
        padding: 34px;
        border-radius: 18px;
        color: white;
        margin: 12px 0 25px 0;
        box-shadow: 0 8px 25px rgba(25,90,45,0.15);
    }}

    .hero h1 {{
        color: white !important;
        font-size: 34px;
        margin-bottom: 8px;
    }}

    .hero p {{
        color: #e4f4e7 !important;
        font-size: 16px;
        margin-bottom: 0;
    }}

    .section-title {{
        font-size: 21px;
        font-weight: 700;
        color: {GREEN};
        margin: 20px 0 8px 0;
    }}

    .info-card {{
        background: {CARD};
        border: 1px solid {BORDER};
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 15px;
    }}

    .info-card h3 {{
        font-size: 18px;
        margin-bottom: 8px;
    }}

    .info-card p {{
        color: {MUTED};
        font-size: 14px;
    }}

    .footer {{
        text-align: center;
        padding: 22px;
        color: {MUTED};
        font-size: 13px;
        border-top: 1px solid {BORDER};
        margin-top: 35px;
    }}

    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown(
    """
    <div style="text-align:center; padding:15px 5px;">
        <div style="font-size:48px;">🌾</div>
        <h2 style="margin-bottom:0;">पीक उत्पादन</h2>
        <p style="font-size:12px; color:#829487;">
            MAHARASHTRA CROP ANALYTICS
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.divider()

st.sidebar.markdown("### 🌱 प्रकल्पाविषयी")

st.sidebar.write(
    "महाराष्ट्रातील जिल्हा, पीक, हंगाम, माती आणि "
    "शेतीविषयक माहितीवरून उत्पादनाचा अंदाज देणारे "
    "मशीन-लर्निंग अॅप."
)

st.sidebar.divider()

st.sidebar.markdown("### 📊 Prediction Information")

st.sidebar.info(
    "हा अंदाज दिलेल्या CSV डेटावर प्रशिक्षित मॉडेलवर आधारित आहे. "
    "हवामान, पाणी, व्यवस्थापन आणि स्थानिक परिस्थितीनुसार "
    "प्रत्यक्ष उत्पादन बदलू शकते."
)

st.sidebar.divider()

st.sidebar.caption("🌿 Smart Agriculture | Maharashtra")


# ==========================================
# MAIN HEADER
# ==========================================

st.markdown(
    """
    <div class="hero">
        <h1>🌾 महाराष्ट्र पीक उत्पादन</h1>
        <p>
            Smart Crop Yield Prediction System
            <br>
            शेतीच्या परिस्थितीनुसार संभाव्य पीक उत्पादनाचा अंदाज मिळवा.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="info-card">
        <h3>👨‍🌾 पीक उत्पादन अंदाज प्रणाली</h3>
        <p>
            तुमच्या शेताची माहिती भरा आणि मशीन लर्निंगच्या
            मदतीने संभाव्य पीक उत्पादनाचा अंदाज मिळवा.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# LOAD DATASET AND MODEL
# ==========================================

@st.cache_data
def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH.name}")

    data = pd.read_csv(DATA_PATH)

    required = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing_columns = [
        column for column in required
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: "
            f"{', '.join(missing_columns)}"
        )

    if data.empty:
        raise ValueError("The dataset has no rows.")

    for column in NUMERIC_COLUMNS + [TARGET_COLUMN]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    return data


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH.name}"
        )

    return joblib.load(MODEL_PATH)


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


# ==========================================
# INPUT FORM
# ==========================================

st.markdown(
    '<div class="section-title">🧑‍🌾 शेताची माहिती भरा</div>',
    unsafe_allow_html=True,
)

st.caption(
    "खालील पर्यायांमधून तुमच्या शेतीशी संबंधित माहिती निवडा."
)

with st.form("crop_yield_form"):

    col1, col2 = st.columns(2)

    form_values = {}

    for index, column in enumerate(FEATURE_COLUMNS):

        destination = col1 if index % 2 == 0 else col2

        with destination:

            if column in CATEGORICAL_COLUMNS:

                options = sorted(
                    dataset[column]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                if not options:
                    st.error(
                        f"{LABELS[column]} साठी डेटामध्ये पर्याय नाहीत."
                    )
                    st.stop()

                form_values[column] = st.selectbox(
                    LABELS[column],
                    options,
                    key=column,
                )

            else:

                values = dataset[column].dropna()

                if values.empty:
                    st.error(
                        f"{LABELS[column]} साठी "
                        "डेटामध्ये संख्यात्मक मूल्ये नाहीत."
                    )
                    st.stop()

                minimum = float(values.min())
                maximum = float(values.max())
                default = float(values.median())

                step = (
                    0.1
                    if column == "Temperature_C"
                    else 0.01
                )

                form_values[column] = st.number_input(
                    LABELS[column],
                    min_value=minimum,
                    max_value=maximum,
                    value=default,
                    step=step,
                    format="%.2f",
                    key=column,
                )

    st.markdown("---")

    submitted = st.form_submit_button(
        "🌱 उत्पादनाचा अंदाज लावा (Predict Crop Yield)",
        type="primary",
        use_container_width=True,
    )


# ==========================================
# PREDICTION RESULT
# ==========================================

if submitted:

    try:

        input_data = pd.DataFrame(
            [
                {
                    column: form_values[column]
                    for column in FEATURE_COLUMNS
                }
            ],
            columns=FEATURE_COLUMNS,
        )

        for column in NUMERIC_COLUMNS:

            value = float(input_data.at[0, column])

            if not np.isfinite(value):
                raise ValueError(
                    f"{LABELS[column]} साठी वैध संख्यात्मक मूल्य द्या."
                )

            low = float(dataset[column].min())
            high = float(dataset[column].max())

            if value < low or value > high:
                raise ValueError(
                    f"{LABELS[column]} चे मूल्य "
                    f"{low:.2f} ते {high:.2f} "
                    "या डेटासेट मर्यादेत असावे."
                )

        prediction = float(
            model.predict(input_data)[0]
        )

        if not np.isfinite(prediction):
            raise ValueError(
                "मॉडेलने वैध अंदाज दिला नाही."
            )

        st.markdown("---")

        st.markdown(
            """
            <div class="section-title">
                📊 पीक उत्पादनाचा निकाल
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.success(
            f"अंदाजित पीक उत्पादन: "
            f"**{prediction:.2f} क्विंटल/हेक्टर**"
        )

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            st.metric(
                "Estimated Crop Yield",
                f"{prediction:.2f}",
                "क्विंटल / हेक्टर",
            )

        with result_col2:

            st.metric(
                "निवडलेले पीक",
                form_values["Crop"],
            )

        st.markdown(
            f"""
            <div class="info-card">
                <h3>🌾 तुमच्या शेताचा अंदाज</h3>
                <p>
                    दिलेल्या परिस्थितीत या पिकाचे संभाव्य
                    उत्पादन सुमारे
                    <strong style="color:{GREEN};">
                        {prediction:.2f} क्विंटल प्रति हेक्टर
                    </strong>
                    असू शकते.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("📋 दिलेली शेतीविषयक माहिती पहा"):

            st.dataframe(
                input_data,
                use_container_width=True,
                hide_index=True,
            )

    except (ValueError, TypeError, KeyError) as error:

        st.error(
            f"अंदाज काढता आला नाही: {error}"
        )

    except (AttributeError, RuntimeError) as error:

        st.error(
            f"अंदाज काढताना अनपेक्षित त्रुटी आली: {error}"
        )


# ==========================================
# FOOTER
# ==========================================

st.markdown(
    """
    <div class="footer">
        🌱 Maharashtra Crop Yield Prediction System
        <br><br>
        Smart Agriculture • Machine Learning • Better Farming
        <br><br>
        Developed for Agricultural Data Analysis
    </div>
    """,
    unsafe_allow_html=True,
)
