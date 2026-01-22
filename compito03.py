
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Carrega Iris
iris = load_iris()
X = iris.data
y = (iris.target == 0).astype(int)  # Binário: 1=setosa, 0=outros

# Split e escala
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
sc = StandardScaler()
X_train_std = sc.fit_transform(X_train)
X_test_std = sc.transform(X_test)

# Treina Perceptron
ppn = Perceptron(eta0=0.1, max_iter=10, random_state=42)  # Nota: use eta0 e max_iter no sklearn
ppn.fit(X_train_std, y_train)

# Avalia
print(f'Acurácia: {ppn.score(X_test_std, y_test):.2f}')
