import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from skimage.transform import resize


class HopfieldNetwork:
    def __init__(self, n_units):
        self.n_units = n_units
        self.W = np.zeros((n_units, n_units))

    def train(self, patterns):
        """Hebbian learning rule"""
        for p in patterns:
            self.W += np.outer(p, p)
        np.fill_diagonal(self.W, 0)
        self.W /= len(patterns)

    def recall(self, pattern, steps):
        """ random update"""
        s = pattern.copy()
        for _ in range(steps * self.n_units):
            i = np.random.randint(0, self.n_units)
            raw = np.dot(self.W[i], s)
            s[i] = 1 if raw >= 0 else -1
        return s
    
    def energy(self, state):
        return -0.5 * state.T @ self.W @ state

    @staticmethod
    def overlap(state, pattern):
        """Similarity measure"""
        return np.dot(state, pattern) / len(pattern)


def preprocess(images, size=28):
    """Resize and binarize images"""
    resized = []
    for img in images:
        small = resize(img, (size, size), anti_aliasing=True)
        small_bin = np.where(small > 0.5, 1, -1)
        resized.append(small_bin.flatten())
    return np.array(resized)


def show_images(original, distorted, recalled, size=28, filename="output.png"):
    fig, axs = plt.subplots(1, 3, figsize=(9, 3))
    titles = ["Original (prototype)", "Distorted (input)", "Recalled (output)"]
    images = [original, distorted, recalled]

    for ax, img, title in zip(axs, images, titles):
        ax.imshow(img.reshape(size, size), cmap="gray")
        ax.set_title(title)
        ax.axis("off")

    plt.savefig(filename, bbox_inches="tight")
    plt.close(fig)


def main():
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # Preprocess 
    x_train_small = preprocess(x_train, size=28)
    x_test_small = preprocess(x_test, size=28)

    # Select prototypes
    prototypes = []
    labels = []
    for digit in range(10):
        idxs = np.where(y_train == digit)[0][:10]
        for idx in idxs:
            prototypes.append(x_train_small[idx])
            labels.append(digit)
    prototypes = np.array(prototypes)
    labels = np.array(labels)

    # Create Hopfield Network
    n_units = 28 * 28
    hopfield = HopfieldNetwork(n_units)
    hopfield.train(prototypes)

    # Pick digit
    i = 10
    original = x_test_small[i]

    # Distort input 
    distorted = original.copy()
    noise_idx = np.random.choice(len(distorted), size=int(0.01 * len(distorted)), replace=False)
    distorted[noise_idx] *= -1

    # Recall
    recalled = hopfield.recall(distorted, steps=100)

    # Match against stored prototypes
    overlaps = [HopfieldNetwork.overlap(recalled, p) for p in prototypes]
    best_idx = np.argmax(overlaps)
    predicted_digit = labels[best_idx]

    print("Energy before recall:", hopfield.energy(distorted))
    print("Energy after recall:", hopfield.energy(recalled))

    print("True label:", y_test[i])
    print("Predicted label after recall:", predicted_digit)

    # Show results
    show_images(original, distorted, recalled, size=28)


if __name__ == "__main__":
    main()
