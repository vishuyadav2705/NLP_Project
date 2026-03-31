import streamlit as st
import requests

# =========================
# Page config
# =========================
st.set_page_config(page_title="Plagiarism Detector", layout="centered")

st.title("🧠 AI-Based Paraphrase Plagiarism Detection")

st.write("Enter two texts to check for plagiarism using AI.")

# =========================
# Input fields
# =========================
text1 = st.text_area("📄 Original Text", height=150)
text2 = st.text_area("📝 Suspected Text", height=150)

# =========================
# Button
# =========================
if st.button("🔍 Check Plagiarism"):

    if text1.strip() == "" or text2.strip() == "":
        st.warning("⚠️ Please enter both texts")
    else:
        try:
            # 🔥 Call FastAPI
            response = requests.post(
                "http://127.0.0.1:8000/predict",
                json={"text1": text1, "text2": text2}
            )

            result = response.json()

            similarity = result["similarity"]
            plag = result["plagiarized"]

            # =========================
            # Display result
            # =========================
            st.subheader("📊 Result")

            st.metric("Similarity Score", f"{similarity:.2f}")

            if plag:
                st.error("🚨 Plagiarism Detected")
            else:
                st.success("✅ No Plagiarism")

        except Exception as e:
            st.error("❌ Could not connect to API. Make sure FastAPI is running.")