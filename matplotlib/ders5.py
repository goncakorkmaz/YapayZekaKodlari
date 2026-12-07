
import matplotlib.pyplot as plt #grafik çizmek için Matplotlib kütüphanesini çağırdık

#1. basit çizgi grafiği oluşturma
gunler= [1,2,3,4,5] #günleri belirleriz
sicaklik = [18,21,19,24,22]  #günlere ait sıcaklıkları belirle
plt.plot(gunler, sicaklik)   # günlere göre sıcaklık grafiği çizeriz
plt.show()               #grafiği ekranda gösteririz

#2.grafiğe başlık ekleme
plt.plot(gunler , sicaklik) #çizgi grafiği oluştururuz  #çizgi grafiği oluştururuz
plt.title("haftalik sicaklik")   #grafiğe başlık ekleriz
plt.show() 

#3. eksenlere isim verme
plt.plot(gunler,sicaklik)
plt.xlabel("gün")
plt.ylabel("sıcaklık(°C)")
plt.show()

#4. grafiğe kılavuz çizgileri ekleme 
plt.plot(gunler , sicaklik)   # çizgi grafiği oluşturma
plt.grid(True)
plt.show()

#5. çizgi rengini değiştirme 
plt.plot(gunler , sicaklik , color ="red")    #çizgiyi kırmızı yapma
plt.show()

# 6. çizgi kalınlığını değiştirme
plt.plot(gunler, sicaklik, linewidth = 3, color ="red")   #çizginin kalınlığı 
plt.show()

#7.noktaları işaretleme
plt.plot(gunler,sicaklik,marker="o")  
plt.show()