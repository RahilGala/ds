import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, ExponentialSmoothing
from statsmodels.datasets import co2

series = co2.load_pandas().data.fillna(method='ffill')['co2']

# SES — no trend, no seasonality
ses = SimpleExpSmoothing(series).fit(smoothing_level=0.2)

# DES — trend only
des = ExponentialSmoothing(series, trend='add').fit()

# Holt-Winters — trend + seasonality
hw = ExponentialSmoothing(series, trend='add',
                          seasonal='add',
                          seasonal_periods=52).fit()

# Forecast next 104 weeks
ses_fc = ses.forecast(104)
des_fc = des.forecast(104)
hw_fc  = hw.forecast(104)

# Plot
plt.figure(figsize=(12, 5))
plt.plot(series, label='Actual')
plt.plot(ses_fc, label='SES')
plt.plot(des_fc, label='DES')
plt.plot(hw_fc,  label='Holt-Winters')
plt.legend()
plt.show()
