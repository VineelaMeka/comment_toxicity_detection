import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import re
import pickle

# --- Constants (should match training environment) ---
max_len = 200       # Maximum sequence length used during training
labels = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']

# --- Function to clean text (must match preprocessing during training) ---
def clean_text(text):
    text = text.lower() # Lowercase the text
    text = re.sub(r'[^a-z\s]', '', text) # Remove non-alphabetic characters
    return text
# --- Load Tokenizer and Model ---
@st.cache_resource
def load_resources():
    # Load tokenizer
    with open('tokenizer.pkl', 'rb') as handle:
        tokenizer = pickle.load(handle)
    # Load LSTM model
    model = tf.keras.models.load_model('LSTM_comment_toxicity.keras')
    return tokenizer, model

tokenizer, model = load_resources()

# --- Streamlit App Layout ---
st.title('Toxic Comment Classifier')
st.write('This application predicts the toxicity of comments using a pre-trained LSTM model.')

# --- Single Comment Prediction ---
st.header('Real-time Comment Analysis')
comment_input = st.text_area('Enter a comment here:', '')

if comment_input:
    cleaned_input = clean_text(comment_input)
    seq_input = tokenizer.texts_to_sequences([cleaned_input])
    padded_input = tf.keras.preprocessing.sequence.pad_sequences(seq_input, maxlen=max_len)

    prediction_probs = model.predict(padded_input)
    st.subheader('Prediction Probabilities:')
    for i, label_name in enumerate(labels):
        st.write(f'{label_name.replace("_", " ").title()}: {prediction_probs[0][i]:.4f}')

    # Display binary predictions based on a threshold
    binary_predictions = (prediction_probs > 0.5).astype(int)
    st.subheader('Binary Predictions (Threshold > 0.5):')
    for i, label_name in enumerate(labels):
        st.write(f'{label_name.replace("_", " ").title()}: {"Positive" if binary_predictions[0][i] == 1 else "Negative"}')

# --- Bulk Prediction via CSV Upload ---
st.header('Bulk Comment Analysis (Upload CSV)')
uploaded_file = st.file_uploader('Upload a CSV file with a \'comment_text\' column', type=['csv'])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    if 'comment_text' in df.columns:
        st.write('Original DataFrame Head:')
        st.dataframe(df.head())

        st.write('Performing bulk predictions...')
        # Preprocess comments
        df['cleaned_comment_text'] = df['comment_text'].apply(clean_text)
        bulk_sequences = tokenizer.texts_to_sequences(df['cleaned_comment_text'])
        bulk_padded_sequences = tf.keras.preprocessing.sequence.pad_sequences(bulk_sequences, maxlen=max_len)

        # Predict
        bulk_prediction_probs = model.predict(bulk_padded_sequences)

        # Add prediction results to DataFrame
        for i, label_name in enumerate(labels):
            df[f'prob_{label_name}'] = bulk_prediction_probs[:, i]
            df[f'is_{label_name}'] = (bulk_prediction_probs[:, i] > 0.5).astype(int)

        st.write('Bulk predictions complete. Results:')
        st.dataframe(df[['comment_text'] + [f'is_{label}' for label in labels] + [f'prob_{label}' for label in labels]].head(10))

        # Option to download results
        csv_output = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label='Download results as CSV',
            data=csv_output,
            file_name='toxic_comments_predictions.csv',
            mime='text/csv',
        )

    else:
        st.error('The uploaded CSV must contain a \'comment_text\' column.')
