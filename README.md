# Predicting NBA Game Outcomes
### A Binary Classification Study Using Season to Date Rolling Averages
**Samuel Luo (sl11518) and Yisheng Wang (yw9430) | Data Bootcamp Final Project | 2026**

---

## Central Question

Can we accurately predict whether the home team wins an NBA game before the ball is tipped?

---

## Repository Structure

```
├── Data_Bootcamp_Final_NBA_EDA_Yisheng___Sam.ipynb
├── Data_Bootcamp_Final_NBA_Modeling_Yisheng___Sam.ipynb
├── Data_Bootcamp_Final_Write-up_Yisheng___Sam.docx
├── README.md
```

---

## Data Source

Game data originates from the official NBA Statistics platform at stats.nba.com, originally retrieved using the nba_api Python library. Because the NBA continuously updates its database with corrections and retroactive adjustments, live API calls produced different results on different days. The raw data was therefore frozen as a CSV committed to a public GitHub repository. Both notebooks load directly from that fixed URL:

```python
raw = pd.read_csv(
    'https://raw.githubusercontent.com/sl11518-stack/nba-data/refs/heads/main/nba_games_raw.csv'
)
```

| Property | Value |
|---|---|
| Seasons covered | 2020-21 through 2024-25 |
| Raw rows | 12,000 (one per team per game) |
| Date range | 2020-12-22 to 2025-04-13 |
| Games after merge | 5,995 |
| Feature matrix | 5,806 games x 18 features |
| Train / Test split | 4,354 / 1,452 (75/25 stratified, random_state=42) |
| Naive baseline precision | 0.5513 |

---

## EDA Notebook

The EDA notebook investigates what statistical factors most strongly predict whether a team wins an NBA game. It is structured across six sections.

**Section 1** loads the raw game logs from the frozen GitHub CSV, separates home and away rows using the MATCHUP column, and merges on GAME_ID to produce one row per game.

**Section 2** examines the target variable. The home team wins 3,305 of 5,995 games, giving a home win rate of 55.13 percent. The seasonal breakdown is as follows:

| Season | Home Win Rate | Games | Notes |
|---|---|---|---|
| 2020-21 | 54.35% | 1,080 | Partial fan attendance due to COVID |
| 2021-22 | 54.39% | 1,230 | |
| 2022-23 | 58.05% | 1,230 | Five season high |
| 2023-24 | 54.31% | 1,230 | Five season low |
| 2024-25 | 54.45% | 1,225 | |

At the franchise level Boston leads at 73.0 percent (200 games) and Detroit trails at 32.16 percent (199 games). The gap of 40.8 percentage points dwarfs the 10 percentage point home court premium, confirming team quality is the dominant variable.

**Section 3** compares average home team statistics in wins versus losses. Winning home teams average 119.52 points versus 107.27 in losses (gap of plus 12.25). Field goal percentage averages 0.4958 in wins versus 0.4453 in losses (gap of plus 0.0504). Rebounds: plus 3.89. Assists: plus 3.14. Turnovers: minus 0.82. Box plot analysis confirms these gaps hold across the full distribution and are not driven by outliers. Point differential analysis shows 1,536 of 5,995 games (25.6 percent) were decided by five points or fewer, establishing a natural ceiling on any pre game predictive model.

**Section 4** covers the correlation heatmap and ranked predictor chart. HOME_PTS carries the strongest positive correlation with HOME_WIN at plus 0.4847, followed by HOME_FG_PCT at plus 0.4547. AWAY_PTS and AWAY_FG_PCT mirror these almost exactly at minus 0.4750 and minus 0.4525, confirming the prediction problem is a head to head efficiency contest.

**Section 5** covers three additional analyses. Pace of play: the median combined score is 226.0 points; high pace games produce a home win rate of 56.0 percent versus 54.2 percent in low pace games (difference of 1.8 percentage points). Shooting splits: teams shoot an average of 0.0065 better in FG% at home (equivalent to 0.65 percentage points) and 0.0075 better in 3P% (0.75 percentage points). Back to back fatigue: when the away team is on a back to back and the home team is rested the home win rate rises to 58.15 percent across 650 games; when the home team is on a back to back the rate falls to 48.88 percent across 491 games. The swing of 9.27 percentage points between best and worst scenario is larger than the precision improvement achieved by any trained model.

**Section 6** summarises all EDA findings.

---

## Modeling Notebook

The modeling notebook trains and evaluates five classification models on 18 season to date rolling features.

### Feature Engineering

For each team and each season, games are sorted chronologically and the cumulative mean of each statistic is computed using expanding().mean().shift(1). The shift(1) ensures the feature for game N reflects only performance through game N minus 1, preventing any data leakage. Nine statistics are rolled for the home team and nine for the away team: PTS, REB, AST, STL, BLK, TOV, FG_PCT, FG3_PCT, and FT_PCT. The first game of each team season is dropped (189 rows removed), leaving a feature matrix of 5,806 games and 18 features.

### Results

| Model | Precision | F-Beta (b=0.5) | Test Accuracy | Confusion Matrix |
|---|---|---|---|---|
| Decision Tree | 0.5700 | 0.5342 | 50.6% | TN=393, FP=258, FN=459, TP=342 |
| K-Nearest Neighbors | 0.5596 | 0.5658 | 51.8% | TN=278, FP=373, FN=327, TP=474 |
| Random Forest | 0.5582 | 0.5858 | 53.2% | TN=188, FP=463, FN=216, TP=585 |
| Logistic Regression | 0.5538 | 0.6048 | 55.1% | TN=33, FP=618, FN=34, TP=767 |
| Neural Network | 0.5522 | 0.6048 | 52.9% | TN=16, FP=635, FN=18, TP=783 |
| Naive Baseline | 0.5513 | n/a | 55.1% | Reference |

All five models exceeded the naive baseline precision of 0.5513. The precision and F-Beta rankings are completely inverted across models, reflecting fundamentally different prediction strategies.

### Model Notes

**Logistic Regression:** Pipeline with StandardScaler. Smallest overfitting gap in the study at 0.4 percentage points (train 54.7%, test 55.1%).

**K-Nearest Neighbors:** Grid search over np.arange(3, 30, 2), starting at k=3 to avoid memorisation at k=1. Optimal k=3. Training accuracy 75.4% versus test accuracy 51.8%.

**Decision Tree:** class_weight equal to balanced, grid search over odd max_depth values from 3 to 19, optimal depth 17. The only model predicting more away wins than home wins (852 versus 600).

**Random Forest:** 100 trees, grid search over odd max_depth values from 3 to 19, optimal depth 13. Overfits more severely than the single Decision Tree (41.8 percentage point gap) despite being an ensemble, because no balanced class weights were applied.

**Neural Network:** nn.Sequential(18 to 128 to 64 to 32 to 1), ReLU activations, BCEWithLogitsLoss, Adam lr=0.001, 50 epochs, torch.manual_seed(42). Training loss decreased from 0.7030 at epoch 1 to 0.6808 at epoch 50.

### Feature Importances

Permutation importance averaged across all four sklearn models places ROLL_HOME_PTS first (approximately 0.109), followed by ROLL_HOME_TOV (approximately 0.099) and ROLL_HOME_AST (approximately 0.077). ROLL_HOME_FT_PCT ranks third in the Random Forest at 0.0945, validating the inclusion of free throw percentage as the ninth statistic.

### Dean Oliver Four Factors Analysis (Section 13)

A separate logistic regression trained on Oliver's four factors (eFG%, TOV Rate, OREB%, FTR) as rolling averages achieves a test precision of approximately 0.5543 with only 8 features, confirming Oliver's framework remains predictively valid in the modern era.

| Factor | Oliver's Weight | Our Model |
|---|---|---|
| eFG% | 40% | approximately 27.5% |
| TOV Rate | 25% | approximately 19.5% |
| OREB% | 20% | approximately 39.0% |
| FTR | 15% | approximately 14.5% |

OREB% receives approximately double Oliver's proposed weight, likely because the three point revolution has flattened eFG% differences across teams in the modern era.

---

## Limitations and Next Steps

- A temporal train test split (training on 2020-23 and testing on 2023-25) would respect the natural time ordering of the data
- Adding a back to back rest differential flag would likely represent the largest single precision improvement, given the 9.27 percentage point swing identified in the EDA
- Incorporating NBA injury reports via nba_api would address load management effects directly
- Flagging late season games for teams outside playoff contention would address tanking behaviour that corrupts the feature outcome relationship
- Adding class_weight equal to balanced to the Random Forest would likely reduce the 41.8 percentage point overfitting gap substantially

---

## References

Coates, D. and Humphreys, B.R. (2012). Novelty effects of new facilities on attendance at professional sporting events. Contemporary Economic Policy, 30(3), pp.363-378.

Loeffelholz, B., Bednar, E. and Bauer, K.W. (2009). Predicting NBA games using neural networks. Journal of Quantitative Analysis in Sports, 5(1).

Oliver, D. (2004). Basketball on Paper: Rules and Tools for Performance Analysis. Potomac Books.

Soebbing, B.P. and Humphreys, B.R. (2013). Do gamblers think that teams tank? Evidence from the NBA. Contemporary Economic Policy, 31(2), pp.301-313.

Zimmermann, A. (2016). Basketball predictions in the NCAAB and NBA: similarities and differences. Statistical Analysis and Data Mining, 9(5), pp.350-364.
