# gerekli kütüphaneler
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

#Iris veri setini yükle
iris = load_iris()

X = iris.data
y = iris.target

# eğitim ve test verilerini ayır
X_egitim, X_test, y_egitim, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# k değerlerini ve başçarı oranlarını tutacak listeler 
k_degerleri = []
basari_oranları =[]

# k değerlerini ve başarı oranlarını tutacak listeler
k_degerleri = []
basari_oranları = []

#k değerlerini 1'den 20' ye kadar dene 
for k in range(1,21):

      # KNN modelini oluştur
      model= KNeighborsClassifier(n_neighbors=k)

      #modeli eğit
      model.fit(X_egitim,y_egitim)

      #test verileriyle tahmin yap
      tahmin = model.predict(X_test)

      #doğruluk oranıı hesapla 
      basari = accuracy_score(y_test, tahmin)

      #sonuçları listelere ekle 
      k_degerleri.append(k)
      basari_oranları.append(basari)

      print("K değeri: " , k, "başarı :", round(basari, 2))

# doğruluk grafiğini çiz
plt.plot(k_degerleri, basari_oranları, marker="o")

#grafik başlığı ve eksen isimleri
plt.title("KNN - K Değerine göre model başarısı")
plt.xlabel("K Değeri")
plt.ylabel("accuracy (doğruluk)")

#y eksenini 0 ile 1 arasında sınırla
plt.ylim(0,1.05)

#ızgara çizgilerini göster
plt.grid()

#grafiği göster
plt.show()
