import os

import requests
import streamlit as st


def main() -> None:
    st.set_page_config(page_title="Sentiment Analysis UI", page_icon="🧠", layout="centered")
    st.title("Twitter Sentiment Analysis")
    st.caption("Enter text, send it to the FastAPI backend, and view sentiment + confidence.")

    api_url = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

    with st.sidebar:
        st.subheader("Settings")
        st.write(f"API URL: `{api_url}`")

        if st.button("Check API health"):
            try:
                r = requests.get(f"{api_url}/health", timeout=5)
                st.write("Status:", r.status_code, r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text)
            except Exception as e:
                st.error(f"Health check failed: {e}")

    text = st.text_area("Text", placeholder="Type something like: I love this product!", height=140)

    if st.button("Predict sentiment"):
        payload = {"text": text}
        try:
            r = requests.post(f"{api_url}/predict", json=payload, timeout=20)
            if r.status_code != 200:
                st.error(f"API error ({r.status_code}): {r.text}")
                return

            data = r.json()
            st.success("Prediction complete")
            st.metric("Sentiment", data.get("sentiment", ""))
            st.metric("Confidence", f"{float(data.get('confidence', 0.0)):.3f}")
        except Exception as e:
            st.error(f"Request failed: {e}")


if __name__ == "__main__":
    main()
