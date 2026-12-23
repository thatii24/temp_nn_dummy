# XOR Neural Network

This project contains a small NumPy neural network that learns the XOR function.

## How It Works

The network has:

- 2 input neurons
- 1 hidden layer with 2 neurons
- 1 output neuron
- Sigmoid activation for the hidden and output layers

The expected XOR outputs are:

| Input | Output |
|---|---|
| `[0, 0]` | `0` |
| `[0, 1]` | `1` |
| `[1, 0]` | `1` |
| `[1, 1]` | `0` |

The network trains for 10,000 iterations using backpropagation and gradient descent.

## Run

```powershell
python light_prediction_nn.py
```

The script prints the rounded predicted output for all four XOR input combinations.
