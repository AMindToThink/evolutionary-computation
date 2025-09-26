import torch
import numpy

fitness = lambda x: -numpy.linalg.norm(x, axis=1)

mu = numpy.array([10, 10])
sigma = 2
population_size = 100
iterations = 1000
step_size = 0.1

for iteration in range(iterations):
    # print(mu)
    population = numpy.random.normal(loc=mu, scale=sigma, size=(100, 2))
    fitnesses = fitness(population)
    fitnesses -= min(fitnesses)
    # mu = mu + (step_size * fitnesses.reshape(-1, 1) * (population - mu)).sum(axis=0)
    # mu = (fitnesses.reshape(-1, 1) * (population)).mean(axis=0)
    mux = (fitnesses * population[:, 0]).sum() / fitnesses.sum()
    muy = (fitnesses * population[:, 1]).sum() / fitnesses.sum()
    import pdb

    # pdb.set_trace()
    mu = numpy.array([mux, muy])
print("Result")
print(mu)
