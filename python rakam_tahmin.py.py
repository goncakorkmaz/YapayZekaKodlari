
import tkinter as tk
from PIL import Image, ImageDraw
import numpy as np
import tensorflow as tf

# 1. MNIST veri setini yükle
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# 2. Verileri normalize et
x_train = x_train / 255.0
x_test = x_test / 255.0

# 3. Yapay sinir ağı modelini oluştur
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

# 4. Modeli derle
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 5. Modeli eğit
print("Model eğitiliyor...")
model.fit(x_train, y_train, epochs=5)

# 6. Model başarısını ölç
loss, accuracy = model.evaluate(x_test, y_test)
print("Model doğruluk oranı:", accuracy)

# 7. Çizim alanı
class RakamTahmin:

    def __init__(self, root):
        self.root = root
        self.root.title("Yapay Sinir Ağı - Rakam Tahmini")

        self.canvas = tk.Canvas(
            root, width=280, height=280, bg="black"
        )
        self.canvas.pack(pady=10)

        self.image = Image.new("L", (280, 280), 0)
        self.draw = ImageDraw.Draw(self.image)

        self.canvas.bind("<B1-Motion>", self.ciz)

        tk.Button(
            root, text="Rakamı Tahmin Et",
            command=self.tahmin
        ).pack(pady=5)

        tk.Button(
            root, text="Temizle",
            command=self.temizle
        ).pack(pady=5)

        self.sonuc = tk.Label(
            root, text="Bir rakam çiz!",
            font=("Arial", 16)
        )
        self.sonuc.pack(pady=10)

    def ciz(self, event):
        x, y = event.x, event.y

        self.canvas.create_oval(
            x-10, y-10, x+10, y+10,
            fill="white", outline="white"
        )

        self.draw.ellipse(
            (x-10, y-10, x+10, y+10),
            fill=255
        )

    def tahmin(self):
        img = self.image.resize((28, 28))
        img_array = np.array(img) / 255.0

        img_array = img_array.reshape(1, 28, 28)

        tahmin = model.predict(img_array, verbose=0)

        rakam = np.argmax(tahmin)
        guven = np.max(tahmin) * 100

        self.sonuc.config(
            text=f"Tahmin: {rakam} | Güven: %{guven:.2f}"
        )

    def temizle(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (280, 280), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.sonuc.config(text="Bir rakam çiz!")

# 8. Uygulamayı çalıştır
root = tk.Tk()
app = RakamTahmin(root)
root.mainloop()
