import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from shared_func import get_cv, get_models, get_selection_cv, AQ10

# Load the data
aq50_df = pd.read_csv('../data/cleaned_aq50.csv')

# drop label column
x = aq50_df.drop(columns=['autistic'])

# select label column
y = aq50_df['autistic']

# question sets to compare
# official AQ-10
aq10_columns = [f'aq_{i}' for i in AQ10]

# our final short form in order of how often each question was picked
final_columns = ['aq_39', 'aq_11', 'aq_1', 'aq_45', 'aq_32',
                 'aq_24', 'aq_10', 'aq_18', 'aq_43', 'aq_33']

question_sets = {
    'All 50': list(x.columns),
    'Official AQ-10': aq10_columns,
}

# our top 10, then cut down to 9, 8, ... 1 by keeping most frequent questions
for k in range(10, 0, -1):
    question_sets[f'Our Top {k}'] = final_columns[:k]

print(f'{len(question_sets)} question sets to test')

TARGET_RECALL = 0.95

# find highest cutoff that still reaches target recall 
def pick_threshold(probabilities, y_true, target=TARGET_RECALL):
    # try cutoffs from 0.99 down to 0.01
    for threshold in np.arange(0.99, 0.0, -0.01):
        predictions = (probabilities >= threshold).astype(int)
        if recall_score(y_true, predictions) >= target:
            return threshold
    return 0.0 # if nothing reaches target, flag everyone

# test one question set & choose cutoff on training people, score on test people afterwards
def eval_with_threshold(model, x, y, questions):
    rows = []

    for train_index, test_index in get_cv().split(x,y):
        x_train = x.iloc[train_index][questions]
        y_train = y.iloc[train_index]
        x_test = x.iloc[test_index][questions]
        y_test = y.iloc[test_index]

        # 1. get probability for each training person from models that didn't see them
        train_probs = cross_val_predict(model, x_train, y_train, cv=get_selection_cv(),
                                         method='predict_proba')[:, 1]
        # 2. pick the cutoff that achieves target recall on training set
        threshold = pick_threshold(train_probs, y_train)

        # 3. train pn all training people, then apply the cutoff to the test people
        model.fit(x_train, y_train)
        test_probs = model.predict_proba(x_test)[:, 1]
        predictions = (test_probs >= threshold).astype(int)
        rows.append({
            'Threshold': threshold,
            'Accuracy': accuracy_score(y_test, predictions),
            'Precision': precision_score(y_test, predictions),
            'Recall': recall_score(y_test, predictions),
            'F1': f1_score(y_test, predictions)
        })
    return pd.DataFrame(rows)

# Run every quesion set with logistic regression
model = get_models()['Logistic Regression']
summary = []

for set_name, questions in question_sets.items():
    print(f'Running set: {set_name}')
    scores = eval_with_threshold(model, x, y, questions)

    # average the 25 splits for this question set
    summary.append({
        'Question Set': set_name,
        'Number of Questions': len(questions),
        'Threshold Mean': scores['Threshold'].mean(),
        'Recall Mean': scores['Recall'].mean(),
        'Recall Std': scores['Recall'].std(),
        'Precision Mean': scores['Precision'].mean(),
        'Precision Std': scores['Precision'].std(),
        'F1 Mean': scores['F1'].mean(),
        'F1 Std': scores['F1'].std(),
        'Accuracy Mean': scores['Accuracy'].mean(),
    })

summary_df = pd.DataFrame(summary)
summary_df.to_csv('../results/aq_recall_95.csv', index=False)

print(summary_df[['Question Set', 'Threshold Mean', 'Recall Mean',
                   'Precision Mean', 'F1 Mean']].round(3).to_string(index=False))