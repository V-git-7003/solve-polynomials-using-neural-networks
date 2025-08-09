import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from numpy.polynomial import Polynomial

# 1. Generate data
def generate_poly_data(n_samples=100_000):
    X, y = [], []
    for _ in range(n_samples):
        roots = np.random.uniform(-10, 10, size=5)
        poly = Polynomial.fromroots(roots)  # monic by default
        coeffs = poly.coef
        coeffs = np.pad(coeffs, (0, 6 - len(coeffs)))  # ensure length 6
        X.append(coeffs[::-1])  # highest degree first
        y.append(sorted(roots))  # order doesn't matter but helps training
    return np.array(X), np.array(y)

X, y = generate_poly_data()

# 2. Define model
model = Sequential([
    Dense(128, activation='relu', input_shape=(6,)),
    Dense(128, activation='relu'),
    Dense(128, activation='relu'),
    Dense(5)  # Output 5 roots
])

model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=30, batch_size=64, verbose=1)

# 3. Test on a new polynomial
test_roots = np.random.uniform(-10, 10, size=5)
poly = Polynomial.fromroots(test_roots)
coeffs = poly.coef
coeffs = np.pad(coeffs, (0, 6 - len(coeffs)))
test_input = coeffs[::-1].reshape(1, -1)

predicted_roots = model.predict(test_input)[0]

print("True roots:     ", np.sort(test_roots))
print("Predicted roots:", np.sort(predicted_roots))
