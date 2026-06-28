import numpy as np
# Optimization problem 
trainExamples = [
    # x,y 
    ((0,2),1),             
    ((-2,0),1),
    ((1,-1),-1)
                 ]
def phi(x):
    return np.array(x)

def initWeights():
    return np.zeros(2)

def trainloss(w):
    return 1.0 / len(trainExamples) * sum(max(1- w.dot(phi(x)) * y,0)  for x, y in trainExamples)

def gradientTrainloss(w):
    return 1.0 / len(trainExamples) * sum(-y * phi(x) if w.dot(phi(x)) * y < 1 else 0 for x, y in trainExamples)

#### Optimization algorithm

def gradientDescent(F, gradientF, initWeights):
    w = initWeights()
    eta = 0.01
    for t in range(51):
        value = F(w)
        grad = gradientF(w)
        w =w - eta * grad
        print(f'epoch {t}: w= {w}, F(w)= {value}, gradientF= {grad}')
        
gradientDescent(trainloss, gradientTrainloss, initWeights)