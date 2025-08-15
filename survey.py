import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables if .env file exists
load_dotenv()
default_api_key = os.getenv("AIzaSyBo6ETkiTczAyB5r19J7xdMMHkYvlVJ2ts")

# Streamlit page setup
st.set_page_config(page_title="Survey Results Dashboard", layout="wide")
st.title("📊 Survey Result Visualization + 🤖 Gemini AI Insights")

# Sidebar: API key input
st.sidebar.header("🔑 Gemini API Key")
api_key = st.sidebar.text_input("Enter your Gemini API Key", type="password", value=default_api_key or "")

if not api_key:
    st.warning("⚠️ Please enter a valid Gemini API Key in the sidebar.")
    st.stop()

# Configure Gemini API
try:
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-2.0-flash')
except Exception as e:
    st.error(f"❌ Failed to initialize Gemini: {e}")
    st.stop()

# Load survey data
st.sidebar.header("📁 Upload or Load Survey File")
uploaded_file = st.sidebar.file_uploader("Upload CSV File", type=["csv"])

@st.cache_data
def load_data(file=None):
    if file:
        return pd.read_csv(file)
    else:
        # Default mock data
        return pd.DataFrame({
            'Name': ['Alice', 'Bob', 'Charlie', 'Diana', 'Ethan'],
            'Age': [28, 35, 22, 40, 30],
            'Gender': ['Female', 'Male', 'Non-binary', 'Female', 'Male'],
            'Satisfaction': [4, 5, 3, 4, 2],
            'Preferred Platform': ['Web', 'Mobile', 'Web', 'Web', 'Mobile'],
            'Would Recommend': ['Yes', 'Yes', 'No', 'Yes', 'No']
        })

df = load_data(uploaded_file)

# Filters
st.sidebar.header("🔍 Data Filters")
gender_filter = st.sidebar.multiselect("Gender", options=df['Gender'].unique(), default=list(df['Gender'].unique()))
platform_filter = st.sidebar.multiselect("Preferred Platform", options=df['Preferred Platform'].unique(), default=list(df['Preferred Platform'].unique()))

filtered_df = df[(df['Gender'].isin(gender_filter)) & (df['Preferred Platform'].isin(platform_filter))]

st.subheader("📄 Filtered Survey Data")
st.dataframe(filtered_df)

# Visualizations
st.subheader("👥 Gender Distribution")
st.bar_chart(filtered_df['Gender'].value_counts())

st.subheader("💻 Preferred Platform")
st.bar_chart(filtered_df['Preferred Platform'].value_counts())

st.subheader("📈 Satisfaction Scores")
fig, ax = plt.subplots()
sns.histplot(filtered_df['Satisfaction'], bins=5, kde=True, ax=ax)
ax.set_title("Satisfaction Distribution")
st.pyplot(fig)

st.subheader("👍 Would Recommend (%)")
recommend_counts = filtered_df['Would Recommend'].value_counts()
fig2, ax2 = plt.subplots()
ax2.pie(recommend_counts, labels=recommend_counts.index, autopct='%1.1f%%', startangle=90)
ax2.axis('equal')
st.pyplot(fig2)

# AI Insights Section
st.subheader("🧠 Gemini AI Insights")

if st.button("Generate AI Summary"):
    with st.spinner("Thinking with Gemini..."):
        try:
            csv_text = filtered_df.to_csv(index=False)
            prompt = f"""
            Analyze this survey data and give insights:
            - Demographic trends
            - Satisfaction insights
            - Platform preferences
            - Recommend behavior
            - 2-3 business recommendations

            Data:
            {csv_text}
            """

            response = model.generate_content(prompt)
            st.success("✅ AI Analysis Generated:")
            st.markdown(response.text)
        except Exception as e:
            st.error(f"❌ Failed to generate AI summary: {e}")

# Optional download
st.download_button("📥 Download Filtered CSV", data=filtered_df.to_csv(index=False), file_name="filtered_survey.csv")
