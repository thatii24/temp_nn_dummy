import numpy as np 
x = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([[0],[1],[1],[0]])

rng = np.random.default_rng(48)
W1 = rng.normal(size=(2,2)); b1 = np.zeros(2)
W2 = rng.normal(size=(2,1)); b2 = np.zeros(1)

def sigmoid(x): return 1/(1+np.exp(-x))

for _ in range(10000):
    h = sigmoid( x @ W1 + b1)
    p = sigmoid( h @ W2 + b2)
    d = p - y
    g = ( d @ W2.T) * h * (1 - h)
    W2 -= h.T @ d; b2 -= d.sum(0)
    W1 -= x.T @ g; b1 -= g.sum(0)

print(p.round(2).ravel())
