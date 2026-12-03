import os

import flwr as fl
import tensorflow as tf
from tensorflow import keras

import os

import flwr as fl
import tensorflow as tf
from tensorflow import keras
import random

import random
import numpy as np # linear algebra
import numpy
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import os,cv2
import numpy as np
import os


random.seed(0)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, BatchNormalization, MaxPool2D, Dropout, Flatten, Dense

from tensorflow.keras.optimizers import SGD
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.metrics import SparseCategoricalAccuracy
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import Activation
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import SGD
from tensorflow.keras import backend as K


# Make TensorFlow log less verbose
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# Load model and data (MobileNetV2, CIFAR-10)
# model = tf.keras.applications.MobileNetV2((32, 32, 3), classes=10, weights=None)
# model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])


# model = keras.Sequential([
#     keras.layers.Flatten(input_shape=(48,48)),
#     keras.layers.Dense(128, activation='relu'),
#     keras.layers.Dense(256, activation='relu'),
#     keras.layers.Dense(7, activation='softmax')
# ])
# model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
# (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

def build_cnn():
    model = keras.Sequential()

    # 1st conv layer
    model.add(keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(48,48,1)))
    model.add(keras.layers.MaxPooling2D((3, 3), strides=(2, 2), padding='same'))
    model.add(keras.layers.BatchNormalization())

    #     # 2nd conv layer
    model.add(keras.layers.Conv2D(32, (3, 3), activation='relu'))
    model.add(keras.layers.MaxPooling2D((3, 3), strides=(2, 2), padding='same'))
    model.add(keras.layers.BatchNormalization())

    #     # 3rd conv layer
    model.add(keras.layers.Conv2D(32, (2, 2), activation='relu'))
    model.add(keras.layers.MaxPooling2D((2, 2), strides=(2, 2), padding='same'))
    model.add(keras.layers.BatchNormalization())

    # flatten output and feed it into dense layer
    model.add(keras.layers.Flatten())
    model.add(keras.layers.Dense(64, activation='relu'))
    model.add(keras.layers.Dropout(0.3))

    # output layer
    model.add(keras.layers.Dense(7, activation='softmax'))
    model.add(keras.layers.Activation("softmax"))

    optimiser = keras.optimizers.Adam(learning_rate=0.0001)
    model.compile(optimizer=optimiser,
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def build_vgg_16():
    base_model = tf.keras.applications.VGG16(
    input_shape = (48, 48, 1), 
    include_top = False, 
    weights = None)

    #Start with a non trainable model
    base_model.trainable = False
    for layer in base_model.layers[:15]:
        layer.trainable = False
    x = base_model.output
    x = keras.layers.Flatten()(x) # Flatten dimensions to for use in FC layers
    x = keras.layers.Dense(512, activation='relu')(x)
    x = keras.layers.Dropout(0.5)(x) # Dropout layer to reduce overfitting
    x = keras.layers.Dense(256, activation='relu')(x)
    x = keras.layers.Dense(7, activation='softmax')(x) # Softmax for multiclass
    cnn = keras.Model(inputs=base_model.input, outputs=x)
    cnn.compile(loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return cnn

def build_resnet_50():
    base_model = tf.keras.applications.ResNet50(input_shape=(48,48,1),include_top=False,weights=None)
    for layer in base_model.layers[:-4]:
        layer.trainable=False
    model = Sequential()

    # 1 - Convolution 
    # extract relevant features from the images
    model.add(base_model) #adding base model of ResNet50
    model.add(BatchNormalization())  
    model.add(Activation('relu'))
    model.add(Dropout(0.25))

    # 2nd Convolution layer
    model.add(Conv2D(128,(5,5), padding='same'))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Dropout(0.25))

    # 3rd Convolution layer
    model.add(Conv2D(512,(3,3), padding='same'))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Dropout(0.25))

    # 4th Convolution layer
    model.add(Conv2D(512,(3,3), padding='same'))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Dropout(0.25))

    # Flattening
    model.add(Flatten())

    # Fully connected layer 1st layer
    # using these features to classify 
    model.add(Dense(256))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Dropout(0.25))

    # Fully connected layer 2nd layer
    model.add(Dense(512))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Dropout(0.25))

    model.add(Dense(7, activation='softmax'))
    model.compile(loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

model=build_cnn()




# Make TensorFlow log less verbose
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

data_path = r'C:\Users\Narayana\Documents\Projects\Project_Phase_1\Dataset\CK+48'
data_dir_list = os.listdir(data_path)

img_rows=256
img_cols=256
num_channel=1

num_epoch=10

img_data_list=[]


for dataset in data_dir_list:
    img_list=os.listdir(data_path+'/'+ dataset)
    print ('Loaded the images of dataset-'+'{}\n'.format(dataset))
    for img in img_list:
        input_img=cv2.imread(data_path + '/'+ dataset + '/'+ img )
        input_img=cv2.cvtColor(input_img, cv2.COLOR_BGR2GRAY)
        input_img_resize=input_img.reshape(48,48,1)
        img_data_list.append(input_img_resize)
        
img_data = np.array(img_data_list)
img_data = img_data.astype('float32')
img_data = img_data/255
img_data.shape

num_classes = 7

num_of_samples = img_data.shape[0]
labels = np.ones((num_of_samples,),dtype='int64')

labels[0:134]=0 #135
labels[135:188]=1 #54
labels[189:365]=2 #177
labels[366:440]=3 #75
labels[441:647]=4 #207
labels[648:731]=5 #84
labels[732:980]=6 #249

names = ['anger','disgust','fear','happy','sadness','surprise','neutral']

def getLabel(id):
    return ['anger','disgust','fear','happy','sadness','surprise','neutral'][id]

temp = list(zip(img_data, labels))
random.shuffle(temp)
train_images, train_labels = zip(*temp)
# res1 and res2 come out as tuples, and so must be converted to lists.
train_images, train_labels = list(train_images), list(train_labels)

test_images=train_images[0:800]
test_labels=train_labels[0:800]

train_images=train_images[800:981]
train_labels=train_labels[800:981]

x_train=numpy.array(train_images)
y_train=numpy.array(train_labels)

x_test=numpy.array(test_images)
y_test=numpy.array(test_labels)


model.fit(x_train[0:10], y_train[0:10], epochs=1)
print(x_train.shape,x_test.shape)


TRAIN_DATA_PER_CLIENT = 9569

# Train 3 times for each image
TRAINING_EPOCHS = 3



# Define Flower client
class My_CLient(fl.client.NumPyClient):
    def get_parameters(self, config):
        return model.get_weights()

    def fit(self, parameters, config,tr=True):
        model.set_weights(parameters)
        model.fit(x_train, y_train, epochs=1)
        model.save("my_model")
        return model.get_weights(), len(x_train), {}

    def evaluate(self, parameters, config):
        model.set_weights(parameters)
        loss, accuracy = model.evaluate(x_test, y_test)
        return loss, len(x_test), {"accuracy": accuracy}


# Start Flower client
fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=My_CLient())