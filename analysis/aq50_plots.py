import pandas as pd
from plots import plot_reduction_curve, plot_question_frequency, plot_top10_vs_aq10, plot_precision_at_recall
from shared_func import AQ10

# Load averages for all models
average_df = pd.read_csv('../results/aq50_reduce_average_all_models.csv',
    dtype={'Question Set Name': str})

# F1 as questions are removed
plot_reduction_curve(average_df, 'F1', 'AQ-10', 
                     'AQ-50: Test F1 as Questions Are Removed',
                     '../plots/aq50_reduction_f1.png')

# Recall as questions are removed
plot_reduction_curve(average_df, 'Recall', 'AQ-10', 
                     'AQ-50: Test Recall as Questions Are Removed',
                     '../plots/aq50_reduction_recall.png')

# Load raw results for all models
all_df = pd.read_csv('../results/aq50_reduce_all_models.csv')
aq10_columns = [f'aq_{i}' for i in AQ10]

# How often each question made the best 10
plot_question_frequency(all_df, aq10_columns, 'AQ-10', 10,
                        'AQ-50: How Often Each Question Was Chosen for the Best 10',
                        '../plots/aq50_question_frequency.png')

# Load final comparison results (all aq50 vs official aq10 vs our top 10)
final_df = pd.read_csv('../results/aq50_final_vs_aq10.csv')

# Our top 10 vs the offical AQ-10 vs all 50 for each model
plot_top10_vs_aq10(final_df, 'F1', 'Our 10 questions vs. the Official AQ-10',
                   '../plots/aq50_top10_vs_aq10.png')

# Load precision at 95% recall results
recall_df = pd.read_csv('../results/aq_recall_95.csv')

# Precision when every set is evaluated at 95% recall 
plot_precision_at_recall(recall_df, 0.95, 'Precision When Catching 95% of Autistic Adults',
                         '../plots/aq50_precision_at_recall.png')
