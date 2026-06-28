import numpy as np
import math
# Optimization problem 
trueW = np.array([1, 2,3,4,5])
def generate():
    x = np.random.randn(len(trueW))
    y = trueW.dot(x) + np.random.randn() 
    # print(f'generated example: x={x}, y={y}')
    return (x,y)

trainExamples = [generate() for _ in range(1000)]


def phi(x):
    return np.array(x)

def initWeights():
    return np.zeros(len(trueW))

def trainloss(w):
    return 1.0 / len(trainExamples) * sum(2*(w.dot(phi(x)) - y) **2 for x, y in trainExamples)

def gradientTrainloss(w):
    return 1.0 / len(trainExamples) * sum(2*(w.dot(phi(x)) - y) * phi(x) for x, y in trainExamples)

def loss(w,i):
    x,y = trainExamples[i]
    return (w.dot(phi(x)) - y) ** 2

def gradientLoss(w,i):
    x,y = trainExamples[i]
    return 2 * (w.dot(phi(x)) - y) * phi(x)



#### Optimization algorithm

def gradientDescent(F, gradientF, initWeights):
    w = initWeights()
    eta = 0.01
    for t in range(500):
        value = F(w)
        grad = gradientF(w)
        w =w - eta * grad
        print(f'epoch {t}: w= {w}, F(w)= {value}, gradientF= {grad}')

def stochasticGradientDescent(F, gradientF, n,  initWeights):
    w = initWeights()
    numUpdates = 0
    for t in range(50):
        for i in range(n):
            value = F(w,i)
            grad = gradientF(w,i)
            numUpdates += 1
            eta = 1 / math.sqrt(numUpdates)
            w = w - eta * grad
            print(f'epoch {t}: w= {w}, i = {i}, F(w)= {value}, gradientF= {grad}, loss={loss(w,i)}, gradientLoss={gradientLoss(w,i)}')
        
# gradientDescent(trainloss, gradientTrainloss, initWeights)
stochasticGradientDescent(loss, gradientLoss, len(trainExamples), initWeights)

# n8n keys 
# eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiI0NDUwMWUxNS0xZGY5LTQ1ZTQtYWYwNC1hM2FmZDJjMzY4ZWYiLCJpc3MiOiJuOG4iLCJhdWQiOiJwdWJsaWMtYXBpIiwiaWF0IjoxNzU1NDE4NjA2LCJleHAiOjE3NTc5OTUyMDB9.eI01D1FWI7oBm5SV8ZwqPIJXxrfiozCp_4HqlGexEeI