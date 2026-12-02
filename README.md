# SMS Spam Detection System

AIML college project: classifies SMS messages as **Spam** or **Ham (Not Spam)**.

## Features
- TF-IDF (unigrams + bigrams) + Multinomial Naive Bayes (alpha = 0.1, chosen by 5-fold cross-validation on training data)
- Streamlit web interface with live message testing and sample messages
- Dataset overview, test accuracy, confusion matrix, classification report
- Works offline: the dataset is bundled as `spam_data.tsv`

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501 if the browser does not open automatically.

## Dataset
UCI SMS Spam Collection (5,572 messages): https://archive.ics.uci.edu/dataset/228/sms+spam+collection

## Note
Educational prototype, not a real-world security filter.
