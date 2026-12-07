from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt
(x_train,y_train),(x_text,y_text)=mnist.load_data()
plt.imshow(x_train[0],cmap="gray")
plt.title("rakam: " + str(y_train[0]))
plt.axis("off")
plt.show()