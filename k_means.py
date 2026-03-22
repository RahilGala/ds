import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

iris = load_iris(as_frame=True)
X = StandardScaler().fit_transform(iris.data)

model = KMeans(n_clusters=3, random_state=42, n_init=10)
model.fit(X)

print("Inertia:", model.inertia_.round(3))

plt.scatter(X[:, 0], X[:, 1], c=model.labels_, cmap='tab10')
plt.title("K-Means Clusters")
plt.show()
