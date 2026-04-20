import numpy as np

# Fungsi sigmoid
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Turunan dari fungsi sigmoid
def sigmoid_derivative(x):
    return x * (1 - x)

# Inisialisasi bobot dan bias secara acak
def initialize_weights(input_size, hidden_size, output_size):
    w_hidden = np.random.randn(input_size + 1, hidden_size)
    w_output = np.random.randn(hidden_size + 1, output_size)
    return w_hidden, w_output

# Fungsi untuk melatih jaringan syaraf tiruan
def train_neural_network(X, Y, input_size, hidden_size, output_size, learning_rate, epochs):
    ## Langkah 1. Inisialisasi bobot dan bias
    w_hidden, w_output = initialize_weights(input_size, hidden_size, output_size)

    ## Langkah 2
    for epoch in range(epochs):
        for i in range(len(X)):
            x = np.append(X[i], 1)  # Menambahkan bias input

            ## Langkah 5
            z_in = np.dot(x, w_hidden)
            z_out = sigmoid(z_in)

            ## Langkah 6
            z_out = np.append(z_out, 1)  # Menambahkan bias hidden layer

            y_in = np.dot(z_out, w_output)
            y_out = sigmoid(y_in)

            ## Langkah 7
            target = Y[i]

            # Backpropagation
            error_output = target - y_out
            delta_output = error_output * sigmoid_derivative(y_out)

            ## Langkah 8
            error_hidden = np.dot(delta_output, w_output[:-1].T)
            delta_hidden = error_hidden * sigmoid_derivative(z_out[:-1])

            ## Langkah 9
            # Update bobot
            w_output += learning_rate * np.outer(z_out, delta_output)
            w_hidden += learning_rate * np.outer(x, delta_hidden)

    return w_hidden, w_output


# Fungsi untuk menghitung MSE
def calculate_mse(X, Y, w_hidden, w_output):
    predictions = []
    for i in range(len(X)):
        x = np.append(X[i], 1)
        z_in = np.dot(x, w_hidden)
        z_out = sigmoid(z_in)
        z_out = np.append(z_out, 1)

        y_in = np.dot(z_out, w_output)
        y_out = sigmoid(y_in)

        predictions.append(y_out)

    mse = np.mean(np.square(Y - predictions))
    return mse


# Fungsi untuk prediksi
def predict(X, w_hidden, w_output):
    x = np.append(X, 1)  # Menambahkan bias input
    z_in = np.dot(x, w_hidden)  # Input ke hidden layer
    z_out = sigmoid(z_in)  # Output hidden layer
    z_out = np.append(z_out, 1)  # Menambahkan bias hidden layer

    y_in = np.dot(z_out, w_output)  # Input ke output layer
    y_out = sigmoid(y_in)  # Output akhir

    return y_out


# Fungsi untuk mencari parameter terbaik
def grid_search(X, Y, input_size, output_size, learning_rates, hidden_sizes, epochs_list):
    best_mse = float('inf')
    best_params = None
    best_v, best_w = None, None

    # Pencarian grid
    for lr in learning_rates:
        for hidden_size in hidden_sizes:
            for epochs in epochs_list:
                print(f"Melatih dengan Learning Rate: {lr}, Hidden Size: {hidden_size}, Epochs: {epochs}")

                v, w = train_neural_network(X, Y, input_size, hidden_size, output_size, lr, epochs)
                mse = calculate_mse(X, Y, v, w)
                # print(mse)

                if mse < best_mse:
                    best_mse = mse
                    best_params = (lr, hidden_size, epochs)
                    best_v, best_w = v, w

    return best_params, best_mse, best_v, best_w


# Data pelatihan XOR
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
Y = np.array([[0], [1], [1], [0]])

# Parameter yang akan dicoba
learning_rates = [0.1, 0.5, 0.01, 0.2]
hidden_sizes = [2, 4, 6]
epochs_list = [1000, 5000, 10000]

# Mencari parameter terbaik
best_params, best_mse, best_acc, best_v, best_w = grid_search(
    X_train, Y_train, X_test, Y_test,
    input_size=X.shape[1], output_size=1,
    learning_rates=learning_rates,
    hidden_sizes=hidden_sizes,
    epochs_list=epochs_list
)

print(f"Parameter terbaik ditemukan: Learning Rate: {best_params[0]}, Hidden Layer Size: {best_params[1]}, Epochs: {best_params[2]}")
print(f"MSE terbaik: {best_mse}")
print(f"Akurasi pada data uji: {best_acc * 100:.2f}%")