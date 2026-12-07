#gerekli kütüphaneler
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

#iris veri setini yükle 
iris = load_iris()

X=iris.data
y= iris.target

#eğitim ve test verilerini ayır
X_egitim, X_test, y_egitim, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
#karar ağacı modelini oluştur
model=DecisionTreeClassifier()

#modeli eğit
model.fit(X_egitim, y_egitim)

#modelin başarısını hesapla 
tahmin = model.predict(X_test)
basari = accuracy_score(y_test, tahmin)

print("model başarı oranı:" , basari)

#kullanıcıdan çiçek özelliklerini al 
print("\nÇiçek özelliklerini giriniz:")


c1 = float(input("çanak yaprağı uzunluğu (cm):"))
c2 = float(input("çanak yaprağı genişliği (cm):"))
c3 = float(input("çanak yaprağı uzunluğu (cm):"))
c4 = float(input("taç yaprağı genişliği (cm):"))


#modelin başarısını hesapla 
tahmin = model.predict(X_test)
basari = accuracy_score(y_test, tahmin)


print("model başarı oranı:", basari)

#kullanıcıdan çiçek özelliklerini al
print("\nçiçek özelliklerini giriniz:")

c1 = float(input("çanak yaprağı uzunluğu (cm):"))
c2 = float(input("çanak yaprağı genişliği (cm):"))
c3 = float(input("çanak yaprağı uzunluğu (cm):"))
c4 = float(input("taç yaprağı genişliği (cm):"))

#tahmin yap
yeni_cicek = [[c1, c2, c3, c4]]

sonuc = model.predict(yeni_cicek)

#tahmin sonucunu yazdır
print("\ntahmin edilen çiçek türü:", iris.target_names[sonuc[0]])
