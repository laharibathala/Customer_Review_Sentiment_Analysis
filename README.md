# Customer Review Sentiment Analysis Using BERT

An NLP-based sentiment analysis application that classifies customer reviews into **Positive, Negative, and Neutral** categories using a fine-tuned BERT model.
Project links
1. Hugging Face Model:
https://huggingface.co/laharibathala/customer-review-sentiment-bert

2. Hugging Face:
https://huggingface.co/

3. Streamlit Live Deployment:
https://share.streamlit.io/

## Project Overview

This project uses a pretrained BERT model from Hugging Face Transformers to understand customer review text and predict its sentiment.

The application provides an interactive interface built with Streamlit, allowing users to enter reviews and view sentiment predictions with confidence scores.

## Technologies Used

- Python
- NLP
- BERT
- Hugging Face Transformers
- PyTorch
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn
- Streamlit

## Dataset

- Dataset: Amazon Reviews Multi (English)
- Training samples: 200,000
- Validation samples: 5,000
- Test samples: 5,000
- Sentiment classes: Negative, Neutral, Positive

## Model Performance

**Test Accuracy: 70.56%**

| Sentiment | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Negative | 0.65 | 0.95 | 0.77 |
| Neutral | 0.38 | 0.16 | 0.22 |
| Positive | 0.90 | 0.73 | 0.81 |

Note: The model performs better on Negative and Positive reviews. Neutral sentiment classification needs further improvement.

## Project Structure

```text
Customer_Review_Sentiment_Analysis/
│
├── app.py
├── train_model.py
├── predict.py
├── evaluate_model.py
├── preprocess_data.py
├── tokenization.py
├── eda.py
├── check_labels.py
├── inspect_dataset.py
├── requirements.txt
├── .gitignore
│
├── dataset/
│   └── processed/
│       ├── sentiment_distribution.png
│       └── review_length_distribution.png
│
└── models/
    └── bert_sentiment_model_v2/
```

The trained model is hosted separately on Hugging Face.

## Hugging Face Model

[View Trained BERT Model](https://huggingface.co/laharibathala/customer-review-sentiment-bert)

## Run Locally

1. Clone the repository:

```bash
git clone https://github.com/laharibathala/Customer_Review_Sentiment_Analysis.git
```

2. Navigate into the project:

```bash
cd Customer_Review_Sentiment_Analysis
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
streamlit run app.py
```

## Application Features

- Customer review text input
- Three-class sentiment prediction
- Prediction confidence score
- Sentiment probability distribution
- Interactive Streamlit dashboard

## Future Improvements

- Improve Neutral sentiment classification.
- Experiment with class balancing.
- Fine-tune BERT with more training epochs.
- Improve model evaluation and deployment performance.

## Author

**Lahari Bathala**

B.Tech – Computer Science and Engineering (AI & ML)

GitHub: [laharibathala](https://github.com/laharibathala)
