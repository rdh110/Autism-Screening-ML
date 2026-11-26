# Autism-Screening-ML

Using machine learning to find the fewest AQ-50 questions needed to predict an adult autism diagnosis, compared against the official AQ-10. Our second goal repeats the process on the 80-question RAADS-R and compares it with the official RAADS-14.

CS171 Machine Learning project, Fall 2026, by Ramjot Dhillon and Allyson Wong.

## How to run

Download the dataset CSV (see Data below) into `data/`, then run these from the `analysis/` folder, in order:

1. `python clean_aq50.py`: keeps the 646 people who took the AQ-50 and saves `data/cleaned_aq50.py`
2. `python aq50_short.py`: PCA plot and baseline scores (all 50 questions vs official AQ-10 questions)
3. `python aq50_reduce.py`: nested backward elimination for all 5 models (**can take hours to run**)
4. `python aq50_final.py`: picks our top 10 questions by frequency and compares them to the official AQ-10
5. `python aq_recall.py`: precision when every question set it tunedto 95% recall
6. `python aq50_plots.py`: makes the report charts in `plots/`

Results are saved to `results/` and charts to `plots/`

## Data

Panzeri, M., & Vagni, W. D. (2026). *Italian RAADS-R* [Data set]. Centro di Ateneo per le Biblioteche dell'Università degli Studi di Padova. https://doi.org/10.25430/RESEARCHDATA.CAB.UNIPD.IT.00001846

The dataset is licensed under CC BY 4.0. It accompanies the study "Validation and Likelihood-Ratio Calibration of the Italian Ritvo Autism Asperger Diagnostic Scale–Revised (RAADS-R)" by Tortora, Ronconi, Gasparini, Moscone, Panzeri, and Vagni.

The data dictionary is included in data/, but the dataset CSV is not. Download RAADS-R_Italian_validation_dataset.csv from https://researchdata.cab.unipd.it/1846/ and place it in the data/ folder.

## License

The code in this repository is licensed under BSD-3-Clause. The dataset in `data/` keeps its original CC BY 4.0 license.
