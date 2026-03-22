import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.datasets import co2
from sklearn.metrics import mean_squared_error

series = co2.load_pandas().data.fillna(method='ffill')['co2']

train = series[:'1990']
test  = series['1991':]

model = ARIMA(train, order=(1, 1, 1)).fit()
forecast = model.forecast(steps=len(test))

print("RMSE:", np.sqrt(mean_squared_error(test, forecast)).round(3))

plt.plot(train, label='Train')
plt.plot(test, label='Actual')
plt.plot(test.index, forecast, '--', label='Forecast')
plt.legend()
plt.show()
