import streamlit as st
import requests


st.set_page_config(page_title="Depression Diagnosis Tool", page_icon="🧠", layout="centered")

st.title("🧠 Depression Diagnosis Assistant")
st.markdown("---")
st.write("Please fill out the assessment below. This tool uses the champion ML model to provide screening support.")


with st.form("diagnosis_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        mood = st.selectbox("Mood Score", ["Low", "Medium", "High"])
        pleasure = st.selectbox("Feeling Pleasure?", ["No", "Maybe", "Yes"])
        health = st.selectbox("Body Health", ["Poor", "Average", "Good"])
        hopelessness = st.selectbox("Feeling Hopeless?", ["Good Hope", "Moderate Hope", "Hopeless"])

    with col2:
        tiredness = st.selectbox("Tiredness Level", ["Low", "Medium", "High"])
        sleep = st.selectbox("Sleep Quality/Hours", ["Poor", "Average", "Good"])
        appetite = st.selectbox("Appetite Change?", ["No", "Maybe", "Yes"])

    submit = st.form_submit_button("Analyze Result")

# 2. Handle the API Call
if submit:
    payload = {
        "mood_score": mood,
        "pleasure": pleasure,
        "body_health": health,
        "tiredness": tiredness,
        "sleep_hours": sleep,
        "appetite_change": appetite,
        "hopelessness": hopelessness
    }

    try:
        # Call the FastAPI backend
        response = requests.post("http://127.0.0.1:8000/predict", json=payload)
        data = response.json()

        if response.status_code == 200:
            # Extract data from our updated nested structure
            res = data['result']
            diagnosis = res['diagnosis']
            # Remove the '%' sign and convert to float for the progress bar
            conf_val = float(res['confidence'].replace('%', ''))
            
            st.markdown("---")
            
            # Color coding the output
            if "Normal" in diagnosis:
                st.success(f"### Result: {diagnosis}")
            elif "Mild" in diagnosis:
                st.warning(f"### Result: {diagnosis}")
            else:
                st.error(f"### Result: {diagnosis}")
            
            st.write(f"**Model Confidence:** {res['confidence']}")
            st.progress(conf_val / 100)

            # Display all probabilities
            with st.expander("View Detailed Probabilities"):
                for label, prob in res['detailed_probabilities'].items():
                    st.write(f"**{label}:** {prob}")
        else:
            st.error(f"API Error: {data.get('detail', 'Unknown error')}")

    except Exception as e:
        st.error(f"Could not connect to the API. Ensure 'main.py' is running on port 8000. Error: {e}")

st.markdown("---")
st.info("Disclaimer: This is for educational/research purposes and not a substitute for professional medical advice.")