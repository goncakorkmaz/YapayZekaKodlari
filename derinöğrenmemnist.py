from tensorflow.keras.datasets import mnist     

(x_train,y_train),(x_test,y_test)=mnist.load_data()

print("Egitim görüntüleri: ", x_train.shape )
print("Egitim ggörüntüleri: ",y_train.shape)
print("Test görüntüleri: ",x_test.shape)
print("Test görüntüleri: ",y_test.shape)


