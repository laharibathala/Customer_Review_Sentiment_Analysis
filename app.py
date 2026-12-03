
import streamlit as st
import torch
import pandas as pd

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Customer Sentiment Analysis",
    page_icon="💬",
    layout="wide"
)


# ==================================================
# 2. CUSTOM COLORFUL CSS THEME
# ==================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(
        135deg,
        #f3e8ff 0%,
        #e0f2fe 50%,
        #fdf2f8 100%
    );
}

/* Main headings */
h1 {
    color: #4c1d95 !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #5b21b6 !important;
    font-weight: 700 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #312e81,
        #6d28d9,
        #9333ea
    );
}

[data-testid="stSidebar"] * {
    color: white !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(
        135deg,
        #ffffff,
        #ede9fe
    );
    border: 1px solid #c4b5fd;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 4px 12px rgba(76, 29, 149, 0.12);
}

/* Buttons */
.stButton > button {
    background: linear-gradient(
        90deg,
        #7c3aed,
        #2563eb
    );
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 25px;
    font-weight: bold;
    transition: 0.3s;
}

.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #6d28d9,
        #1d4ed8
    );
    color: white;
    border: none;
    transform: scale(1.02);
}

/* Text area */
.stTextArea textarea {
    background-color: #ffffff;
    border: 2px solid #a78bfa;
    border-radius: 12px;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #c4b5fd;
    border-radius: 12px;
}

/* Alert messages */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Dividers */
hr {
    border-color: #c4b5fd;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. MODEL CONFIGURATION
# ==================================================

MODEL_PATH = "laharibathala/customer-review-sentiment-bert"

SENTIMENT_LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}


# ==================================================
# 4. LOAD BERT MODEL
# ==================================================

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH
    )

    model.eval()

    return tokenizer, model


# ==================================================
# 5. SENTIMENT PREDICTION FUNCTION
# ==================================================

def predict_sentiment(review, tokenizer, model):

    inputs = tokenizer(
        review,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():

        outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=1
    )[0]

    predicted_class = torch.argmax(
        probabilities
    ).item()

    sentiment = SENTIMENT_LABELS[predicted_class]

    confidence = probabilities[predicted_class].item()

    return sentiment, confidence, probabilities


# ==================================================
# 6. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("💬 Sentiment AI")

st.sidebar.write(
    "Customer Review Analysis"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Analyze Review",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("🤖 Model Information")

st.sidebar.write("**Model:** BERT")

st.sidebar.write(
    "**Task:** Sentiment Classification"
)

st.sidebar.write("**Classes:** 3")

st.sidebar.write(
    "**Framework:** Hugging Face"
)

st.sidebar.divider()

st.sidebar.caption(
    "AI-powered Customer Review Analysis"
)


# ==================================================
# 7. LOAD MODEL
# ==================================================

with st.spinner("Loading BERT model..."):

    tokenizer, model = load_model()


# ==================================================
# 8. DASHBOARD PAGE
# ==================================================

if page == "Dashboard":

    st.title(
        "💬 Customer Review Sentiment Analysis"
    )

    st.write(
        "An AI-powered application that analyzes customer "
        "reviews using a fine-tuned BERT NLP model."
    )

    st.divider()

    st.success(
        "BERT model loaded successfully!"
    )

    # Project overview

    st.subheader("📊 Project Overview")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "🤖 Model",
            "BERT"
        )

    with col2:

        st.metric(
            "📌 Sentiment Classes",
            "3"
        )

    with col3:

        st.metric(
            "🎯 Test Accuracy",
            "70.56%"
        )

    st.divider()

    # Sentiment categories

    st.subheader(
        "🎨 Supported Sentiment Categories"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.success("😊 Positive")

        st.write(
            "Reviews expressing satisfaction."
        )

    with col2:

        st.info("😐 Neutral")

        st.write(
            "Reviews expressing neutral opinions."
        )

    with col3:

        st.error("😞 Negative")

        st.write(
            "Reviews expressing dissatisfaction."
        )

    st.divider()

    # Model performance

    st.subheader(
        "📈 Model Performance"
    )

    st.write(
        "The BERT model achieved 70.56% accuracy "
        "on the 5,000-review test dataset."
    )

    performance_data = pd.DataFrame({

        "Sentiment": [
            "Negative",
            "Neutral",
            "Positive"
        ],

        "Precision": [
            0.65,
            0.38,
            0.90
        ],

        "Recall": [
            0.95,
            0.16,
            0.73
        ],

        "F1-Score": [
            0.77,
            0.22,
            0.81
        ]

    })

    st.dataframe(
        performance_data,
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "Neutral sentiment recall is currently 16%. "
        "The model performs better on Negative and Positive "
        "reviews. Neutral predictions should be interpreted "
        "with care."
    )

    st.info(
        "Select Analyze Review from the sidebar to predict "
        "the sentiment of a customer review."
    )


# ==================================================
# 9. ANALYZE REVIEW PAGE
# ==================================================

elif page == "Analyze Review":

    st.title(
        "🔍 Analyze Customer Review"
    )

    st.write(
        "Enter a customer review below to predict its sentiment."
    )

    st.divider()

    review = st.text_area(
        "✍️ Enter Customer Review",

        placeholder=(
            "Example: This product is amazing. "
            "I really love it!"
        ),

        height=150
    )

    if st.button(
        "🚀 Analyze Sentiment",
        type="primary"
    ):

        if review.strip():

            with st.spinner(
                "Analyzing customer review..."
            ):

                sentiment, confidence, probabilities = (
                    predict_sentiment(
                        review,
                        tokenizer,
                        model
                    )
                )

            st.divider()

            st.subheader(
                "📊 Sentiment Analysis Result"
            )

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Predicted Sentiment",
                    sentiment
                )

            with col2:

                st.metric(
                    "Confidence Score",
                    f"{confidence * 100:.2f}%"
                )

            # Sentiment result message

            if sentiment == "Positive":

                st.success(
                    "😊 This review expresses positive sentiment."
                )

            elif sentiment == "Negative":

                st.error(
                    "😞 This review expresses negative sentiment."
                )

            else:

                st.info(
                    "😐 This review expresses neutral sentiment."
                )

            st.divider()

            # Probability distribution

            st.subheader(
                "📈 Sentiment Probability Distribution"
            )

            probability_data = pd.DataFrame({

                "Sentiment": [
                    "Negative",
                    "Neutral",
                    "Positive"
                ],

                "Probability (%)": [
                    probabilities[0].item() * 100,
                    probabilities[1].item() * 100,
                    probabilities[2].item() * 100
                ]

            })

            st.bar_chart(
                probability_data.set_index(
                    "Sentiment"
                )
            )

            st.subheader(
                "📋 Probability Details"
            )

            st.dataframe(
                probability_data.style.format(
                    {
                        "Probability (%)": "{:.2f}%"
                    }
                ),
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning(
                "Please enter a customer review first."
            )


# ==================================================
# 10. ABOUT PROJECT PAGE
# ==================================================

elif page == "About Project":

    st.title(
        "📘 About the Project"
    )

    st.write(
        "Customer Review Sentiment Analysis Using BERT "
        "is an NLP-based machine learning project."
    )

    st.divider()

    st.subheader(
        "🎯 Project Objective"
    )

    st.write(
        "The objective is to classify customer reviews into "
        "Positive, Negative, and Neutral sentiment categories "
        "using a fine-tuned BERT model."
    )

    st.divider()

    st.subheader(
        "🛠️ Technologies Used"
    )

    technologies = [

        "Python",

        "Natural Language Processing (NLP)",

        "BERT",

        "Hugging Face Transformers",

        "PyTorch",

        "Pandas",

        "Streamlit"

    ]

    for technology in technologies:

        st.write(
            f"✅ {technology}"
        )

    st.divider()

    st.subheader(
        "📊 Model Evaluation"
    )

    st.metric(
        "Test Dataset Accuracy",
        "70.56%"
    )

    evaluation_data = pd.DataFrame({

        "Sentiment": [
            "Negative",
            "Neutral",
            "Positive"
        ],

        "Precision": [
            0.65,
            0.38,
            0.90
        ],

        "Recall": [
            0.95,
            0.16,
            0.73
        ],

        "F1-Score": [
            0.77,
            0.22,
            0.81
        ]

    })

    st.dataframe(
        evaluation_data,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader(
        "🔄 Project Workflow"
    )

    workflow = [

        "1. Dataset Collection",

        "2. Data Preprocessing",

        "3. Exploratory Data Analysis",

        "4. BERT Tokenization",

        "5. Model Fine-Tuning",

        "6. Model Evaluation",

        "7. Sentiment Prediction",

        "8. Streamlit Application"

    ]

    for step in workflow:

        st.write(step)

    st.divider()

    st.subheader(
        "💡 Project Outcome"
    )

    st.write(
        "The application uses a fine-tuned BERT model "
        "to analyze customer reviews and classify them "
        "into three sentiment categories."
    )


# ==================================================
# 11. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align: center;
        color: #6b21a8;
        padding: 15px;
        font-weight: bold;
    ">
        💬 Customer Review Sentiment Analysis Using BERT
        <br>
        Built with Python | NLP | BERT | Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
