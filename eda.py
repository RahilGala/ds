from sklearn.datasets import load_iris
import seaborn as sns
import matplotlib.pyplot as plt

iris = load_iris(as_frame=True)
df = iris.data
df['target'] = iris.target

print(df.shape)
print(df.describe())
print(df.isnull().sum())

sns.heatmap(df.corr(), annot=True)
plt.show()

sns.pairplot(df, hue='target')
plt.show()
