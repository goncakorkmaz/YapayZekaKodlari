# Gerekli kütüphaneleri ekleyelim
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Iris veri setini yükleyelim
iris = load_iris()

#Çiçek ölçümlerini alalım
x = iris.data

#Çiçek türlerini alalım
y = iris.target

#Verileri eğitim ve test olarak ayıralım
x_egitim, x_test, y_egitim, y_test =train_test_split(
    x, y, test_size=0.2, random_state=42

)

# KNN modelini oluşturma
model = KNeighborsClassifier(n_neighbors=3)

#Modeli eğitim verileriyle eğitelim
model.fit(x_egitim, y_egitim)

#yeni bir çiçeğin ölçülerini girelim 
#sırasıyla: çanak yaprak uzunluğu ,genişliği,
#taç yaprak uzunluğu, genişliği
yeni_cicek = [[5.1, 3.5, 1.4, 0.2]]

#model ile çiçeğin türünü tahmin edelim
tahmin = model.predict(yeni_cicek)

#tahmin sonucundaki sayısal değeri çiçek adına dönüştürelim 
çiçek_adi = iris.target_names[tahmin[0]]

#tahmin sonucunu ekrana yazdıralım
print("tahmin edilen çiçek türü:", çiçek_adi)
