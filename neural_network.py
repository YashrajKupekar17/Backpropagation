
import numpy as np

class Network(object):
    def __init__(self, sizes, output_activation="sigmoid", loss="binary_crossentropy"):
        self.num_layers = len(sizes)
        self.sizes = sizes

        # initialize parameters
        self.weights = [np.random.randn(y, x) for x, y in zip(sizes[:-1], sizes[1:])]
        self.biases = [np.random.randn(y, 1) for y in sizes[1:]]

        # save choices
        self.output_activation_name = output_activation
        self.loss_name = loss

        # dictionary mapping names → functions
        self.activation_functions = {
            "sigmoid": self.sigmoid,
            "softmax": self.softmax,
        }

        self.loss_functions = {
            "binary_crossentropy": self.binary_crossentropy,
            "crossentropy": self.categorical_crossentropy,
        }


    def sigmoid(self, z):
        return 1.0 / (1.0 + np.exp(-z))
    def sigmoid_prime(self, z):
        a = self.sigmoid(z)
        return a * (1 - a)

    def softmax(self, z):
        exp_z = np.exp(z - np.max(z))
        return exp_z / np.sum(exp_z, axis=0, keepdims=True)



    def forward_pass(self, x):
        a = x
        pre_activations = []
        activations = [a]

        # hidden layers use sigmoid by default (can be updated later)
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            z = np.dot(w, a) + b
            a = self.sigmoid(z)
            pre_activations.append(z)
            activations.append(a)

        # output layer uses chosen activation
        w, b = self.weights[-1], self.biases[-1]
        z = np.dot(w, a) + b
        pre_activations.append(z)

        output_activation = self.activation_functions[self.output_activation_name]
        a = output_activation(z)
        activations.append(a)

        return a, pre_activations, activations

    
    def binary_crossentropy(self, y_true, y_pred):
        epsilon = 1e-12
        y_pred = np.clip(y_pred, epsilon, 1-epsilon)
        return -np.sum(
            y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)
        )

    def categorical_crossentropy(self, y_true, y_pred):
        epsilon = 1e-12
        y_pred = np.clip(y_pred, epsilon, 1-epsilon)
        return -np.sum(y_true * np.log(y_pred))

    def compute_loss(self, y_true, y_pred):
        loss_fn = self.loss_functions[self.loss_name]
        return loss_fn(y_true, y_pred)

    def back_propagation(self, y_pred, y, pre_activations, activations):

        grad_b = [np.zeros(b.shape) for b in self.biases]
        grad_w = [np.zeros(w.shape) for w in self.weights]
        delta = [np.zeros(z.shape) for z in pre_activations]

       # 1. Output layer delta
        if self.output_activation_name == "softmax" and self.loss_name == "crossentropy":
            delta[-1] = y_pred - y

        elif self.output_activation_name == "sigmoid" and self.loss_name == "binary_crossentropy":
            delta[-1] = y_pred - y

        else:
            raise ValueError("Invalid (output_activation, loss) combination")


        # 2. Backpropagate
        for k in range(self.num_layers-2, -1, -1):

            # compute gradients
            grad_b[k] = delta[k]
            grad_w[k] = np.dot(delta[k], activations[k].T)

            # stop if at input layer
            if k == 0:
                break

            # Compute delta for layer below
            grad_activ = np.dot(self.weights[k].T, delta[k])
            delta[k-1] = grad_activ * self.sigmoid_prime(pre_activations[k-1])

        return grad_w, grad_b

    def evaluate(self, test_data):
        """Return accuracy on test dataset."""
        correct = 0

        for x, y in test_data:
            y_pred, _, _ = self.forward_pass(x)

            # Case 1: Softmax + Crossentropy → classification
            if self.output_activation_name == "softmax":
                pred_class = np.argmax(y_pred)
                true_class = np.argmax(y)
                if pred_class == true_class:
                    correct += 1

            # Case 2: Sigmoid + BCE → threshold at 0.5
            elif self.output_activation_name == "sigmoid":
                pred_bin = (y_pred >= 0.5).astype(int)
                true_bin = y.astype(int)
                if np.array_equal(pred_bin, true_bin):
                    correct += 1

        return correct / len(test_data)

    def stochastic_gradient_descent(self,training_examples,eta,epochs,test_data=None):
        """This function does the parameter updation
            eta is the learning rate
        """
        for ep in range(epochs):
            for x,y in training_examples:
                y_pred,pre_activations, activations = self.forward_pass(x)
                w_gradients , b_gradients = self.back_propagation(y_pred,y,pre_activations,activations)
                for i in range(len(self.weights)):
                    self.weights[i] -= eta * w_gradients[i]
                    self.biases[i] -= eta * b_gradients[i]
                
            if test_data is not None:
                accuracy = self.evaluate(test_data)
                print(f"Epoch {ep+1}/{epochs} - Accuracy: {accuracy*100:.2f}%")
    def train(self, training_data, epochs, lr, mode="sgd", batch_size=None, test_data=None):
        """
        mode can be: "sgd", "batch", "mini-batch"
        lr = learning rate
        batch_size is only used when mode == "mini-batch"
        """

        n = len(training_data)

        for ep in range(epochs):
            
            # Shuffle training data every epoch
            np.random.shuffle(training_data)

            # -------------------------------
            # 1. STOCHASTIC GRADIENT DESCENT
            # -----------------------------------
            if mode == "sgd":
                for x, y in training_data:
                    y_pred, pre, act = self.forward_pass(x)
                    grad_w, grad_b = self.back_propagation(y_pred, y, pre, act)

                    # Update parameters
                    for i in range(len(self.weights)):
                        self.weights[i] -= lr * grad_w[i]
                        self.biases[i] -= lr * grad_b[i]

            # -------------------------------
            # 2. BATCH GRADIENT DESCENT
            # -----------------------------------
            elif mode == "batch":
                # Accumulate all gradients
                total_grad_w = [np.zeros(w.shape) for w in self.weights]
                total_grad_b = [np.zeros(b.shape) for b in self.biases]

                for x, y in training_data:
                    y_pred, pre, act = self.forward_pass(x)
                    grad_w, grad_b = self.back_propagation(y_pred, y, pre, act)

                    for i in range(len(self.weights)):
                        total_grad_w[i] += grad_w[i]
                        total_grad_b[i] += grad_b[i]

                # Update once per epoch
                for i in range(len(self.weights)):
                    self.weights[i] -= lr * total_grad_w[i] / n
                    self.biases[i] -= lr * total_grad_b[i] / n

            # ---------------------------------
            # 3. MINI-BATCH GRADIENT DESCENT
            # -------------------------------------
            elif mode == "mini-batch":
                if batch_size is None:
                    raise ValueError("batch_size must be provided for mini-batch mode")

                # slice training data into chunks
                for k in range(0, n, batch_size):
                    mini_batch = training_data[k: k + batch_size]

                    total_grad_w = [np.zeros(w.shape) for w in self.weights]
                    total_grad_b = [np.zeros(b.shape) for b in self.biases]

                    for x, y in mini_batch:
                        y_pred, pre, act = self.forward_pass(x)
                        grad_w, grad_b = self.back_propagation(y_pred, y, pre, act)

                        for i in range(len(self.weights)):
                            total_grad_w[i] += grad_w[i]
                            total_grad_b[i] += grad_b[i]

                    # Update after mini-batch
                    for i in range(len(self.weights)):
                        self.weights[i] -= lr * total_grad_w[i] / len(mini_batch)
                        self.biases[i] -= lr * total_grad_b[i] / len(mini_batch)

            else:
                raise ValueError("Invalid mode. Choose: 'sgd', 'batch', or 'mini-batch'.")

            # Evaluate after epoch
            if test_data is not None:
                acc = self.evaluate(test_data)
                print(f"Epoch {ep+1}/{epochs} - Accuracy: {acc*100:.2f}%")

                

training_data = [
    (np.array([[0],[0]]), np.array([[0]])),
    (np.array([[0],[1]]), np.array([[1]])),
    (np.array([[1],[0]]), np.array([[1]])),
    (np.array([[1],[1]]), np.array([[0]])),
]
test_data = training_data
net = Network(
    sizes=[2, 2, 1],
    output_activation="sigmoid",
    loss="binary_crossentropy"
)
net.train(
    training_data=training_data,
    epochs=10000,
    lr=0.5,
    mode="sgd",
    test_data=test_data
)




print("\nXOR Predictions:")
for x, y in training_data:
    pred, _, _ = net.forward_pass(x)
    print(f"Input: {x.T}  Predicted: {pred.flatten()}  Rounded: {(pred>=0.5).astype(int)}  True: {y.flatten()}")


# sizes = [3, 4, 4, 3]
# net = network([3, 4, 4, 3])

# x = np.array([[0.5],
#               [0.2],
#               [0.9]])
# output, zs, activations = net.forward_pass(x)
# print("Final Output (Network Prediction):")
# print(output)

# print("\nPre-activation values (z) layer-wise:")
# for i, z in enumerate(zs, 1):
#     print(f"Layer {i} z shape: {z.shape}")

# print("\nActivation values (a) layer-wise:")
# for i, a in enumerate(activations, 1):
#     print(f"Layer {i} a shape: {a.shape}")

