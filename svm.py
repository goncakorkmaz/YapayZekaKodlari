import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

# 1. Iris veri setini yükleme
iris = load_iris()
X, y = iris.data, iris.target

# 2. Veri setini eğitim (%70) ve test (%30) olarak ayırma
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 3. SVM (Support Vector Classifier) modelini kurma ve eğitme
svm_model = SVC()
svm_model.fit(X_train, y_train)
svm_pred = svm_model.predict(X_test)
svm_acc = accuracy_score(y_test, svm_pred)

# 4. Naive Bayes (GaussianNB) modelini kurma ve eğitme
nb_model = GaussianNB()
nb_model.fit(X_train, y_train)
nb_pred = nb_model.predict(X_test)
nb_acc = accuracy_score(y_test, nb_pred)

# Başarı oranlarını konsola yazdırma
print(f'SVM Başarı Oranı: %{svm_acc * 100:.2f}')
print(f'Naive Bayes Başarı Oranı: %{nb_acc * 100:.2f}')

# 5. Sonuçları grafikleştirme
models = ['SVM', 'Naive Bayes']
accuracies = [svm_acc * 100, nb_acc * 100]

plt.figure(figsize=(7, 5))
sns.barplot(x=models, y=accuracies, palette='Set2')

plt.ylim(0, 105)
plt.ylabel('Başarı Oranı (%)', fontsize=12)
plt.title(
    'SVM vs Naive Bayes - Iris Veri Seti Başarı Karşılaştırması', fontsize=12
)

# Barların üzerine yüzde değerlerini yazdırma
for i, v in enumerate(accuracies):
  plt.text(i, v + 2, f'%{v:.2f}', ha='center', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.show()





