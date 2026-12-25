
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from pathlib import Path
from urllib.parse import urlparse

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="PhishCatcher",
    page_icon="🛡️",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "phishing_model.joblib"

# -----------------------------------
# LOAD TRAINED MODEL
# -----------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()


# -----------------------------------
# URL FEATURE EXTRACTION
# Must match training code
# -----------------------------------

def extract_features(url):

    url = str(url).lower()

    parsed = urlparse(
        url if "://" in url else "http://" + url
    )

    features = [
        len(url),
        url.count("."),
        url.count("-"),
        url.count("@"),
        url.count("?"),
        url.count("="),
        url.count("/"),
        url.count("//"),
        sum(c.isdigit() for c in url),
        int("https" in url),
        int("http" in url),
        int("login" in url),
        int("verify" in url),
        int("secure" in url),
        int(bool(re.search(
            r"\d+\.\d+\.\d+\.\d+",
            parsed.netloc
        )))
    ]

    return features


# -----------------------------------
# PREDICTION FUNCTION
# -----------------------------------

def predict_url(url):

    features = extract_features(url)

    input_data = np.array([features])

    prediction = int(model.predict(input_data)[0])

    if prediction == 1:
        return "Phishing", "High Risk"

    return "Legitimate", "Lower Risk"


# -----------------------------------
# APPLICATION TITLE
# -----------------------------------

st.title("🛡️ PhishCatcher")

st.subheader(
    "Client-Side-Style Phishing URL Detection Using Machine Learning"
)

st.write(
    "Analyze suspicious URLs using a locally stored "
    "Machine Learning model."
)

st.warning(
    "A prediction is only a risk estimate. "
    "Do not enter passwords or personal information on a site "
    "just because it is classified as legitimate. "
    "This application analyzes URL text and does not visit websites."
)

st.divider()


# -----------------------------------
# SINGLE URL DETECTION
# -----------------------------------

st.header("🔍 Single URL Detection")

url_input = st.text_input(
    "Enter a website URL",
    placeholder="https://example.com"
)

if st.button("Check URL", use_container_width=True):

    if not url_input.strip():

        st.warning("Please enter a URL.")

    else:

        try:

            prediction, risk = predict_url(url_input.strip())

            st.subheader("Analysis Result")

            if prediction == "Phishing":

                st.error("⚠️ Phishing URL detected")

            else:

                st.success("✅ Classified as legitimate")

            st.write("**Prediction:**", prediction)
            st.write("**Risk category:**", risk)

        except Exception as error:

            st.error(f"Prediction failed: {error}")


st.divider()


# -----------------------------------
# BULK URL DETECTION
# -----------------------------------

st.header("📂 Bulk URL Detection")

st.write(
    "Upload a CSV file containing a URL column "
    "to analyze multiple URLs."
)

uploaded_file = st.file_uploader(
    "Upload CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:

        uploaded_df = pd.read_csv(uploaded_file)

        # Find URL column without case sensitivity
        url_column = next(
            (
                column for column in uploaded_df.columns
                if column.strip().lower() == "url"
            ),
            None
        )

        if url_column is None:

            st.error(
                "CSV file must contain a column named URL."
            )

        else:

            if st.button(
                "Analyze All URLs",
                use_container_width=True
            ):

                results = []

                for url in uploaded_df[url_column]:

                    if pd.isna(url) or not str(url).strip():

                        results.append("Invalid / Empty URL")

                    else:

                        prediction, risk = predict_url(
                            str(url).strip()
                        )

                        results.append(prediction)

                uploaded_df["Prediction"] = results

                st.subheader("Bulk Analysis Results")

                st.dataframe(
                    uploaded_df,
                    use_container_width=True
                )

                csv_data = uploaded_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download Results CSV",
                    data=csv_data,
                    file_name="phishing_analysis_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )

    except Exception as error:

        st.error(f"CSV processing failed: {error}")


# -----------------------------------
# FOOTER
# -----------------------------------

st.divider()

st.caption(
    "PhishCatcher | Machine Learning Based Phishing URL Analysis"
)
