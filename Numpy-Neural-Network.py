

import numpy as np

np.random.seed(42)

def sigmoid(z):
    return 1/(1+np.exp(-z))


def sigmoid_derivative(a):
    return a*(1-a)

def initalize_parameters(input_size,hidden_size,output_size):
    np.random.seed(42)
    params={
        "w1":np.random.randn(hidden_size,input_size) * 0.5,
        "b1":np.zeros((hidden_size,1)),
        "w2" : np.random.randn(output_size,hidden_size) *0.5,
        "b2": np.zeros((output_size, 1))
    }
    return params

def forward_propagation(params,X):
    w1,b1,w2,b2=params["w1"],params["b1"],params["w2"],params["b2"]
    z1 = np.dot(w1, X) + b1
    a1=sigmoid(z1)

    z2 = np.dot(w2, a1) + b2
    a2=sigmoid(z2)

    cache={"z1":z1,"a1":a1,"z2":z2,"a2":a2,"X":X}
    return a2,cache

def compute_loss(a2,Y):
    m=Y.shape[1]
    e=1e-8
    cost=-(1/m) * np.sum(Y*np.log(a2+e) + (1-Y) * np.log(1-a2+e))
    return cost

def backward_propagation(params,cache,cost,Y):
    a1,a2=cache["a1"],cache["a2"]
    m=Y.shape[1]
    w2=params["w2"]
    delta_output=a2-Y
    dw2 = (1 / m) * np.dot(delta_output, a1.T)
    db2 =(1/m) * np.sum(delta_output,axis=1,keepdims=True)

    delta_hidden = np.dot(w2.T, delta_output) * sigmoid_derivative(a1)
    dw1 = (1 / m) * np.dot(delta_hidden, cache["X"].T)
    db1 = (1 / m) * np.sum(delta_hidden, axis=1,keepdims=True)

    grades={"dw1":dw1,"db1":db1,"dw2":dw2,"db2":db2}
    return grades

def update_parameters(params, grads, learning_rate):
    params["w1"] -= learning_rate * grads["dw1"]
    params["b1"] -= learning_rate * grads["db1"]
    params["w2"] -= learning_rate * grads["dw2"]
    params["b2"] -= learning_rate * grads["db2"]
    return params


def train(X,Y,epochs=1000,learning_rate=0.5,hidden_size=3,print_every=100):

    input_size=X.shape[0]
    output_size=Y.shape[0]

    params=initalize_parameters(input_size, hidden_size, output_size)
    cost=[]

    for epoc in range(epochs):
        a2,cache=forward_propagation(params,X)
        co=compute_loss(a2,Y)
        cost.append(co)

        grades=backward_propagation(params,cache,co,Y)
        params=update_parameters(params,grades,learning_rate)

        if epoc % print_every == 0:
            print(f"epoch : {epoc} | loss : {co}")

    return params,cost


def predict(X,params):
    a2,_=forward_propagation(params,X)
    return (a2>0.5).astype(int)







from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X,y=make_classification(n_samples=500,n_features=2,n_redundant=0,n_clusters_per_class=1,n_informative=2,random_state=42)
x_train,x_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
sc=StandardScaler()
x_train=sc.fit_transform(x_train)
x_test=sc.transform(x_test)

x_train_T = x_train.T  # (2, 400)
y_train_T = y_train.reshape(1, -1)  # (1, 400)
x_test_T = x_test.T
y_test_T = y_test.reshape(1, -1)

params,cost=train(X=x_train_T,Y=y_train_T)

train_pred=predict(x_train_T,params)
test_pred=predict(x_test_T,params)

train_acc = np.mean(train_pred == y_train_T) * 100
test_acc = np.mean(test_pred == y_test_T) * 100

print(f"Train accuracy : {train_acc}")
print(f"Test accuracy : {test_acc}")
