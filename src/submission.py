#!/usr/bin/python

import random
from typing import Callable, Dict, List, Tuple, TypeVar, DefaultDict
from util import *

FeatureVector = Dict[str, int]
WeightVector = Dict[str, float]
Example = Tuple[FeatureVector, int]

############################################################
# Problem 1: binary classification
############################################################

############################################################
# Problem 1a: feature extraction


def extractWordFeatures(x: str) -> FeatureVector:
    """
    Extract word features for a string x. Words are delimited by
    whitespace characters only.
    @param string x:
    @return dict: feature vector representation of x.
    Example: "I am what I am" --> {'I': 2, 'am': 2, 'what': 1}
    """
    
    # ### START CODE HERE ###
    return Counter(x.split())
    # ### END CODE HERE ###


############################################################
# Problem 1b: stochastic gradient descent

T = TypeVar("T")


def learnPredictor(
    trainExamples: List[Tuple[T, int]],
    validationExamples: List[Tuple[T, int]],
    featureExtractor: Callable[[T], FeatureVector],
    numEpochs: int,
    eta: float,
) -> WeightVector:
    """
    Given |trainExamples| and |validationExamples| (each one is a list of (x,y)
    pairs), a |featureExtractor| to apply to x, and the number of epochs to
    train |numEpochs|, the step size |eta|, return the weight vector (sparse
    feature vector) learned.

    You should implement stochastic gradient descent.

    Notes:
    - Only use the trainExamples for training!
    - You should call evaluatePredictor() on both trainExamples and validationExamples
    to see how you're doing as you learn after each epoch.
    - The predictor should output +1 if the score is precisely 0.
    """
    weights = {}  # feature => weight
    # ### START CODE HERE ###
    for epoch in range(numEpochs):
        for x, y in trainExamples:
            phi = featureExtractor(x)
            score = dotProduct(weights, phi)
            if score * y < 1:
                # Update weights
                for feature, value in phi.items():
                     weights[feature] = weights.get(feature, 0.0) + eta * y * value
    # ### END CODE HERE ###
    return weights


############################################################
# Problem 1c: generate test case


def generateDataset(numExamples: int, weights: WeightVector) -> List[Example]:
    """
    Return a set of examples (phi(x), y) randomly which are classified correctly by
    |weights|.
    """
    random.seed(42)

    # Return a single example (phi(x), y).
    # phi(x) should be a dict whose keys are a subset of the keys in weights
    # and values can be anything (randomize!) with a score for the given weight vector.
    # y should be 1 or -1 as classified by the weight vector.
    # y should be 1 if the score is precisely 0.

    # Note that the weight vector can be arbitrary during testing.
    def generateExample() -> Tuple[Dict[str, int], int]:
        phi = {}
        # ### START CODE HERE ###
        if not weights:
            phi['bias'] = 1
        else :
            weights_keys = list(weights.keys())
            num_features = random.randint(1, len(weights_keys))
            subset_keys = random.sample(weights_keys, num_features)
            for key in subset_keys:
                phi[key] = random.randint(1, 10)
            score = dotProduct(weights, phi)
            if score > 0:
                y = 1
            else:
                y = -1
        # ### END CODE HERE ###
        return (phi, y)

    return [generateExample() for _ in range(numExamples)]


############################################################
# Problem 1d: character features


def extractCharacterFeatures(n: int) -> Callable[[str], FeatureVector]:
    """
    Return a function that takes a string |x| and returns a sparse feature
    vector consisting of all n-grams of |x| without spaces mapped to their n-gram counts.
    EXAMPLE: (n = 3) "I like tacos" --> {'Ili': 1, 'lik': 1, 'ike': 1, ...
    You may assume that n >= 1.
    """

    def extract(x):
        
        # ### START CODE HERE ###
        x = x.replace(" ", "") # Remove spaces
        features = {}
        for i in range(len(x) - n + 1):
            ngram = x[i:i+n]
            features[ngram] = features.get(ngram, 0) + 1
        return features
        # ### END CODE HERE ###

    return extract


############################################################
# Problem 1e:
#
# Helper function to test 1e.
#
# To run this function, run the command from termial with `n` replaced
#
# $ python -c "from submission import *; testValuesOfN(n)"
#


def testValuesOfN(n: int):
    """
    Use this code to test different values of n for extractCharacterFeatures
    This code is exclusively for testing.
    Your full written solution for this problem must be submitted.
    """
    trainExamples = readExamples("polarity.train")
    validationExamples = readExamples("polarity.dev")
    featureExtractor = extractCharacterFeatures(n)
    weights = learnPredictor(
        trainExamples, validationExamples, featureExtractor, numEpochs=20, eta=0.01
    )
    outputWeights(weights, "weights")
    outputErrorAnalysis(
        validationExamples, featureExtractor, weights, "error-analysis"
    )  # Use this to debug
    trainError = evaluatePredictor(
        trainExamples,
        lambda x: (1 if dotProduct(featureExtractor(x), weights) >= 0 else -1),
    )
    validationError = evaluatePredictor(
        validationExamples,
        lambda x: (1 if dotProduct(featureExtractor(x), weights) >= 0 else -1),
    )
    print(
        (
            "Official: train error = %s, validation error = %s"
            % (trainError, validationError)
        )
    )


############################################################
# Problem 2b: K-means
############################################################


def kmeans(
    examples: List[Dict[str, float]], K: int, maxEpochs: int
) -> Tuple[List, List, float]:
    """
    examples: list of examples, each example is a string-to-float dict representing a sparse vector.
    K: number of desired clusters. Assume that 0 < K <= |examples|.
    maxEpochs: maximum number of epochs to run (you should terminate early if the algorithm converges).
    Return: (length K list of cluster centroids,
            list of assignments (i.e. if examples[i] belongs to centers[j], then assignments[i] = j),
            final reconstruction loss)
    """
    # ### START CODE HERE ###
    random.seed(42)  # For reproducibility
    N = len(examples)
    centers = [dict(examples[i]) for i in random.sample(range(N), K)]
    assignments = [None] * N

    def squaredDistance(v1, v2):
        keys = set(v1.keys()) | set(v2.keys())
        return sum((v1.get(k, 0.0) - v2.get(k, 0.0)) ** 2 for k in keys)

    for epoch in range(maxEpochs):
        # Assign step
        new_assignments = []
        for ex in examples:
            dists = [squaredDistance(ex, c) for c in centers]
            new_assignments.append(dists.index(min(dists)))
        if new_assignments == assignments and epoch > 0:
            break
        assignments = new_assignments

        # Update step
        cluster_sums = [{} for _ in range(K)]
        cluster_counts = [0] * K
        for idx, a in enumerate(assignments):
            for k, v in examples[idx].items():
                cluster_sums[a][k] = cluster_sums[a].get(k, 0.0) + v
            cluster_counts[a] += 1
        for k in range(K):
            if cluster_counts[k] > 0:
                # Average each feature
                centers[k] = {key: val / cluster_counts[k] for key, val in cluster_sums[k].items()}
            else:
                # Empty cluster: reinitialize to a random example
                centers[k] = dict(random.choice(examples))

    # Compute reconstruction loss
    loss = 0.0
    for i, ex in enumerate(examples):
        loss += squaredDistance(ex, centers[assignments[i]])
    return centers, assignments, loss
    # ### END CODE HERE ###
