# Spam Email Detector

A Python project to classify emails as spam or ham using Naïve Bayes and TF-IDF.

## Features

- Train your own spam/ham classifier using a public dataset
- Streamlit web UI:
  - Paste email text to check for spam
  - Fetch and classify your last 5 Gmail emails (Inbox or Spam folder)
- Uses Gmail App Password for secure access (no need to store your main password)

## Setup

1. **Clone the repository:**
  ```bash
  git clone https://github.com/yourusername/spam-email-detector.git
  cd spam-email-detector
  ```

2. **Install dependencies:**
  ```bash
  pip install -r requirements.txt
  ```

3. **Download the dataset:**
  - Place `spam_ham_dataset.csv` from [Kaggle Dataset 1](https://www.kaggle.com/datasets/venky73/spam-mails-dataset) into the `datasets/` folder.

4. **Train the model:**
  ```bash
  python train_model.py
  ```
  This will create the `model/` folder with the trained model and vectorizer.

5. **Run the Streamlit app:**
  ```bash
  streamlit run app.py
  ```

## Usage

- **Paste email text** in the web UI to check if it’s spam or ham.

## Notes

- The project does not store or log your emails.

## License

MIT
