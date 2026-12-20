# Literature Review

## Machine Learning for Weather Prediction

Machine learning is increasingly used in weather forecasting to
identify complex relationships between meteorological variables
and improve predictions of future atmospheric conditions.

This literature review focuses on approaches relevant to our project,
including temperature prediction, precipitation classification,
wind speed forecasting and the evaluation of machine learning models.

The selected studies provide a theoretical and methodological
foundation for comparing regression and classification algorithms,
engineering meteorological features and evaluating prediction
performance across different locations and time periods.

## Selected Studies

### 1. WeatherBench — Benchmarking Weather Forecasting Models

Rasp, S., Dueben, P. D., Scher, S., Weyn, J. A., Mouatadid, S.,
& Thuerey, N. (2020). WeatherBench: A Benchmark Data Set for
Data-Driven Weather Forecasting.
*Journal of Advances in Modeling Earth Systems, 12*(11), e2020MS002203.
[DOI](https://doi.org/10.1029/2020MS002203)

The authors introduced a benchmark dataset derived from ERA5 for
evaluating data-driven weather forecasting methods. They compared
persistence forecasts, linear regression, neural networks and
physics-based models using standardized evaluation metrics.

**Relevance to our project:** We apply a similar evaluation approach
by comparing machine learning algorithms against a persistence
baseline and using RMSE to assess regression performance.

### 2. Neural Networks for Temperature Forecasting

Rasp, S., & Lerch, S. (2018). Neural Networks for Postprocessing
Ensemble Weather Forecasts.
*Monthly Weather Review, 146*(11), 3885–3900.
[DOI](https://doi.org/10.1175/MWR-D-18-0187.1)

The authors investigated neural networks for improving 48-hour
temperature forecasts at 537 weather stations in Germany.
Their approach outperformed conventional postprocessing methods,
while additional hidden layers did not improve prediction quality.

**Relevance to our project:** We evaluated different MLP architectures
for next-day maximum temperature prediction. Our best configuration
used a single hidden layer with 32 neurons, illustrating the importance
of evaluating model complexity through validation.

### 3. Random Forests for Precipitation Forecasting

Loken, E. D., Clark, A. J., McGovern, A., Flora, M.,
& Knopfmeier, K. (2019). Postprocessing Next-Day Ensemble
Probabilistic Precipitation Forecasts Using Random Forests.
*Weather and Forecasting, 34*(6), 2017–2044.
[DOI](https://doi.org/10.1175/WAF-D-19-0109.1)

The authors applied Random Forests to calibrate next-day
precipitation forecasts across the United States. Their results
demonstrated improvements in forecast reliability, Brier skill
scores and ROC-AUC compared with raw ensemble forecasts.

**Relevance to our project:** We use Random Forest classification
to estimate next-day rain probabilities and evaluate predictions
using ROC-AUC, F1 and Brier score. The study also highlights
the importance of evaluating probabilistic forecast quality.

### 4. Random Forests for Wind Speed Forecasting

Vassallo, D., Krishnamurthy, R., Sherman, T.,
& Fernando, H. J. S. (2020). Analysis of Random Forest
Modeling Strategies for Multi-Step Wind Speed Forecasting.
*Energies, 13*(20), 5488.
[DOI](https://doi.org/10.3390/en13205488)

The authors investigated Random Forest strategies for forecasting
wind speed one to six hours ahead. They compared direct and
recursive forecasting approaches against a persistence baseline
and evaluated prediction accuracy using RMSE.

**Relevance to our project:** We apply Random Forest regression
to predict the next day's maximum wind speed and compare its
performance against persistence using MAE and RMSE.

### 5. Systematic Comparison of Machine Learning Methods

Schulz, B., & Lerch, S. (2022). Machine Learning Methods for
Postprocessing Ensemble Forecasts of Wind Gusts:
A Systematic Comparison.
*Monthly Weather Review, 150*(1), 235–257.
[DOI](https://doi.org/10.1175/MWR-D-21-0150.1)

The authors compared eight statistical and machine learning
methods for probabilistic wind gust forecasting using data from
175 weather stations in Germany. Neural network approaches
achieved the best overall predictive performance.

**Relevance to our project:** We adopt a similar methodology
by comparing multiple algorithms, separating training and
validation periods, and evaluating regression performance
using MAE and RMSE on independent test data.


### 6. Classification Threshold Optimization and F1 Score

Lipton, Z. C., Elkan, C., & Naryanaswamy, B. (2014).
Optimal Thresholding of Classifiers to Maximize F1 Measure.
In *Machine Learning and Knowledge Discovery in Databases*,
ECML PKDD 2014, Lecture Notes in Computer Science,
Vol. 8725, pp. 225–239. Springer.
[DOI](https://doi.org/10.1007/978-3-662-44851-9_15)

The authors investigated the relationship between classification
thresholds and F1 scores in binary and multilabel classification.
They demonstrated that the threshold maximizing F1 can differ
from the commonly used default threshold of 0.5.

**Relevance to our project:** We optimized classification thresholds
on validation data to improve rain prediction under class imbalance.
For Gradient Boosting, reducing the threshold from 0.50 to 0.21
improved validation F1 from 0.4583 to 0.5547.


## Summary

The reviewed studies support the use of machine learning for
weather forecasting and emphasize the importance of systematic
model comparison, appropriate evaluation metrics and independent
validation.

Our project applies these principles by evaluating five machine
learning approaches across three prediction tasks. The results
show that different algorithms perform best for different
meteorological variables.

MLP achieved the lowest validation MAE for temperature, Random
Forest achieved the lowest validation MAE for wind speed, and
Gradient Boosting achieved the highest validation ROC-AUC for
rain prediction. Threshold optimization further improved the
classification performance of the selected rain model.