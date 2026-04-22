# 🧠 Simple Neural Network — Rust Implementation

A minimal **Neural Network** implementation in Rust. This project demonstrates the core concepts of a neural network with **1 node, 1 input, and 1 output (Yes / No)**, including a training loop that adjusts *weight* and *bias* until the model produces correct predictions.

---

## 📌 Overview

This neural network is the simplest possible model featuring:

- **1 Input Node** — accepts a numerical value as input
- **1 Output Node** — produces a binary decision: `1` (Yes) or `0` (No)
- **Training Loop** — iteratively adjusts *weight* and *bias* based on the dataset using a configurable *learning rate* and *threshold*

The goal of training is to find the optimal **weight** and **bias** values that produce predictions matching the actual labels in the dataset.

---

## 🗂️ Project Structure

```
simple-nn/
├── Cargo.toml
└── src/
    ├── main.rs           # Application entry point
    ├── lib.rs            # Setup, implementation call, and tests
    ├── attribute.rs      # Config and Dataset structs
    └── simple_neuron.rs  # Neural network implementation
```

### File Descriptions

| File | Description |
|---|---|
| `src/main.rs` | Entry point — calls the main function from `lib.rs` |
| `src/lib.rs` | Sets up configuration & dataset, invokes the NN implementation, and displays results |
| `src/attribute.rs` | Defines the `Config` struct (configuration) and `DataPoint` struct (dataset) |
| `src/simple_neuron.rs` | Training logic: forward pass, error calculation, and weight/bias update |

---

## ⚙️ Input

### `Config` Struct — Neural Network Configuration

```rust
pub struct Config {
    pub learning_rate: f64,   // Learning speed (e.g. 0.1)
    pub threshold: f64,       // Activation threshold for output (e.g. 0.5)
    pub weight: f64,          // Starting weight before training (e.g. 0.0)
    pub bias: f64,            // Starting bias before training (e.g. 0.0)
}
```

### `DataPoint` Struct — Dataset

```rust
pub struct DataPoint {
    pub input: f64,           // Input value
    pub actual_action: f64,   // Expected / actual label (0.0 or 1.0)
}
```

---

## 📤 Output

After the training process, the program will display:

| Output | Description |
|---|---|
| `action` | Final decision per data point: `1` (Yes) or `0` (No) |
| `weight` | Adjusted weight value after training |
| `bias` | Adjusted bias value after training |

Example terminal output:

```
Dataset { input: 0.1, actual_action: 0.0 }
Params { learning_rate: 0.1, threshold: 0.5, weight: -0.682, bias: 0.617 }
epoch 1 Prediction Action = 1, Actual Action 0

Action Wrong, Adjust value Weight and Bias!

epoch 2 weight -0.7889789274022911, bias 0.7110210725977089 | Actual 0 Prediction 1
epoch 3 weight -0.795508486192219, bias 0.704491513807781 | Actual 0 Prediction 1
...
...
epoch 100 weight -1.3539581769464153, bias 0.14604182305358432 | Actual 0 Prediction 1
epoch 101 weight -1.3589847889489624, bias 0.1410152110510373 | Actual 0 Prediction 1
------------------------------------
Found !, new weight -1.3639975794251413, new bias 0.1360024205748583
Prediction Action = 0, Actual Action 0
```

---

## 🚀 How to Run

Make sure [Rust and Cargo](https://www.rust-lang.org/tools/install) are installed on your machine.

### Run the application

```bash
cargo run
```

### Run and save output to a file

```bash
cargo run > output.txt
```

> The `output.txt` file will contain the full training history log and final prediction results.

---

## 🧮 How It Works

```
Input (x)
    |
    v
[ x * weight + bias ]  -->  Activation Function (threshold)  -->  Output (0 or 1)
```

### Training Process (Perceptron Learning Rule)

1. **Forward Pass** — Compute the net input: `net = input * weight + bias`
2. **Activation** — If `net >= threshold` → output `1`, otherwise → `0`
3. **Calculate Error** — `error = actual - output`
4. **Update Weight** — `weight = weight + learning_rate * error * input`
5. **Update Bias** — `bias = bias + learning_rate * error`
6. Repeat until all predictions are correct or the maximum number of epochs is reached

---

## 🛠️ Dependencies

This project requires no external dependencies. It uses only the **Rust standard library**.

```toml
# Cargo.toml
[package]
name = "neural-network"
version = "0.1.0"
edition = "2024"
```

---
