# Student Score Predictor

A simple machine learning project that predicts how much a student would score in an exam based on the number of hours they studied. Built using linear regression in Python.

## What it does

- Loads a dataset of 25 students with their study hours and exam scores
- Visualizes the relationship between hours and scores using scatter plots
- Trains a linear regression model on 80% of the data
- Evaluates performance on the remaining 20% using Mean Absolute Error (MAE)
- Predicts scores for any new input of study hours

## Tech Stack

- Python 3
- pandas, numpy
- scikit-learn
- matplotlib

## How to run

1. Clone the repo
```bash
git clone https://github.com/ShivamK91/Student-Score-Predictor.git
cd Student-Score-Predictor
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Run the script
```bash
python predict_scores.py
```

## Results

- MAE on test set: ~3.92 points
- Model equation: Score = 9.68 * Hours + 2.83
- Prediction for 4.5 hours of study: ~46 marks

## Plots

The script generates two plots:
- `scatter_plot.png` - Raw data visualization
- `regression_line.png` - Fitted regression line over the data

## Dataset

The dataset (`scores.csv`) contains 25 entries with two columns:
- **Hours** - Number of hours a student studied
- **Scores** - Marks obtained in the exam
