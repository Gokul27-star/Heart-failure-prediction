[README.md](https://github.com/user-attachments/files/36278121/README.md)
# Heart Disease Risk Checker

A web app that estimates heart disease risk from 13 health values. Built with Python, scikit-learn and Streamlit.

**Educational project only. It is not a medical diagnosis.** The model predicts the presence of
coronary heart disease; it does not predict heart failure.

## Run it on your computer
Needs Python 3.12 or newer.

    pip install -r requirements.txt
    streamlit run app.py

## Files
- `app.py` - the web app
- `train_model.py` - trains the model and creates `model.pkl`
- `model.pkl` - the trained model
- `data/processed.cleveland.data` - the dataset
- `requirements.txt` - libraries needed
- `.streamlit/config.toml` - colours and theme

## Dataset
UCI Heart Disease, Cleveland subset: 303 rows (297 used after removing missing values), 13 features.
https://archive.ics.uci.edu/dataset/45/heart-disease (licence: CC BY 4.0).
Creators: Janosi, Steinbrunn, Pfisterer, Detrano.

## Model
Logistic regression with feature scaling. Test accuracy 83.3%, recall 78.6%, 10-fold cross-validation 83.2%.
