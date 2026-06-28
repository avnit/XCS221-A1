import numpy as np
# Optimization problem 
# Linear regression with gradient descent
trainExamples = [ 
    (1,1),             
    (2,3),
    (4,3)
                 ]
def phi(x):
    return np.array([1,x])

def initWeights():
    return np.zeros(2)

def trainloss(w):
    return 1.0 / len(trainExamples) * sum(2*(w.dot(phi(x)) - y) **2 for x, y in trainExamples)

def gradientTrainloss(w):
    return 1.0 / len(trainExamples) * sum(2*(w.dot(phi(x)) - y) * phi(x) for x, y in trainExamples)

#### Optimization algorithm

def gradientDescent(F, gradientF, initWeights):
    w = initWeights()
    eta = 0.01
    for t in range(1000):
        value = F(w)
        grad = gradientF(w)
        w =w - eta * grad
        print(f'epoch {t}: w= {w}, F(w)= {value}, gradientF= {grad}')
        
gradientDescent(trainloss, gradientTrainloss, initWeights)