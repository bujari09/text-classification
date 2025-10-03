# Text Classification Project - AG News Dataset

This project is a **text classification system** that predicts the category 
of a given news article. It uses the **AG News dataset** and supports
multiple models (Logistic Regression and Naive Bayes). Users can interact 
with the model either via a **CLI (Command Line Interface)** or a **FastAPI 
endpoint**.

The system includes:
- Data preprocessing (cleaning text, removing stopwords, lowercasing)
- TF-IDF feature extraction
- Comparison of Logistic Regression and Naive Bayes models
- Evaluation metrics (accuracy, precision, recall, F1-score)
- Confusion matrix visualization
- Probabilistic predictions
- Warnings for unknown/invalid inputs

## Dataset

**AG News Classification Dataset**  
- **Source:**(https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset)  
- **Number of Categories:** 4  
  - 0: World  
  - 1: Sports  
  - 2: Business  
  - 3: Sci/Tech  
- **Number of Samples:**  
  - Training: 120,000  
  - Testing: 7,600  
  - > The dataset is publicly accessible and contains thousands of labeled
    > news articles suitable for text classification.
    > 
> ## Installation


1. **Clone the repository**
2. Create and activate a virtual environment
3. **Clone the repository**

    pip install -r requirements.txt

Requirements include: numpy, pandas, scikit-learn, nltk, datasets, tqdm, 
joblib, seaborn, matplotlib, fastapi, uvicorn.

> ##  Running the Project

   **1. CLI Mode**

Run the main Python script to classify text via command line. 
The system prints predicted probabilities for both models and flags
unknown input if no recognized words are found.

**2. FastAPI Mode**

Run with FastAPI (REST API)

Start an API server to send text classification requests.

python -m uvicorn main_api:app --reload

Default routes:

http://127.0.0.1:8000/ → Welcome message

http://127.0.0.1:8000/docs → Swagger UI (interactive API docs)

http://127.0.0.1:8000/predict → Prediction endpoint.

Example request:

POST request to /predict with JSON:

{
  "text": "The stock market saw a big drop today."
}

Example response:

{
  "logistic_regression": {
    "World": "2.15%",
    "Sports": "0.34%",
    "Business": "95.80%",
    "Sci/Tech": "1.71%",
    "predicted": "Business"
  },

  "naive_bayes": {
    "World": "1.05%",
    "Sports": "0.15%",
    "Business": "97.50%",
    "Sci/Tech": "1.30%",
    "predicted": "Business"
  }
}
