# Cardiovascular Disease Prediction - Flask Application

A machine learning web application for predicting cardiovascular disease risk using Gradient Boosting Classifier.

## Features

- 🎯 **Interactive Prediction Form**: User-friendly form to input patient data
- 📊 **Performance Metrics Dashboard**: Comprehensive visualization of model performance
- 📈 **Multiple Visualizations**: 
  - Confusion Matrix
  - ROC Curve
  - Feature Importance
  - Data Distribution Charts
- 🚀 **Deployment Ready**: Configured for free hosting platforms

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure you have the data file `cardio_train.csv` or `Heart_cardio.csv` in the project directory

3. Run the application:
```bash
python app.py
```

4. Open your browser and navigate to `http://localhost:5000`

## Project Structure

```
.
├── app.py                      # Main Flask application (all backend logic)
├── requirements.txt            # Python dependencies
├── Procfile                    # For Heroku deployment
├── runtime.txt                 # Python version
├── templates/                  # HTML templates (frontend)
│   ├── index.html             # Home page with prediction form
│   ├── result.html            # Prediction results page
│   ├── metrics.html           # Performance metrics dashboard
│   └── error.html             # Error page
├── cardio_train.csv           # Original dataset
├── Heart_cardio.csv           # Processed dataset
└── model.pkl                  # Trained Gradient Boosting model
```

## Deployment

### Heroku Deployment

1. Create a Heroku account and install Heroku CLI
2. Login to Heroku:
```bash
heroku login
```

3. Create a new app:
```bash
heroku create your-app-name
```

4. Deploy:
```bash
git push heroku main
```

### Other Platforms

The application can be deployed on:
- **Render**: Connect your GitHub repo
- **Railway**: Import from GitHub
- **PythonAnywhere**: Upload files via web interface

## Model Information

- **Algorithm**: Gradient Boosting Classifier
- **Features**: Age, Gender, Height, Weight, Blood Pressure, Cholesterol, Glucose, Lifestyle factors
- **Performance**: High F1 score and recall for detecting cardiovascular disease

## Technologies Used

- Flask (Web Framework)
- scikit-learn (Machine Learning)
- pandas, numpy (Data Processing)
- matplotlib, seaborn (Visualization)

## Author

23010101312 - Priya Zalavadiya - 737

