import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.datasets import co2

df = co2.load_pandas().data.fillna(method='ffill')

df.plot()
plt.show()

seasonal_decompose(df, model='additive', period=52).plot()
plt.show()
