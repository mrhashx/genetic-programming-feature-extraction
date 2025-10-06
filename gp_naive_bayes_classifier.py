import operator
import random
import numpy as np
from deap import base, creator, tools, gp, algorithms
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

def protected_div(left, right):
    try:
        return left / right
    except ZeroDivisionError:
        return 1

def generate_circular_data(n_samples=500):
    theta1 = np.random.uniform(0, 2 * np.pi, n_samples)
    r1 = np.random.uniform(0.9, 1.1, n_samples)
    x1 = r1 * np.cos(theta1)
    y1 = r1 * np.sin(theta1)
    class1 = np.column_stack((x1, y1))
    
    theta2 = np.random.uniform(0, 2 * np.pi, n_samples)
    r2 = np.random.uniform(2.9, 3.1, n_samples)
    x2 = r2 * np.cos(theta2)
    y2 = r2 * np.sin(theta2)
    class2 = np.column_stack((x2, y2))
    
    X = np.vstack((class1, class2))
    y = np.hstack((np.zeros(n_samples), np.ones(n_samples)))
    
    return train_test_split(X, y, test_size=0.3, random_state=RANDOM_SEED)

def setup_gp():
    pset = gp.PrimitiveSet("MAIN", 2)
    pset.addPrimitive(operator.add, 2)
    pset.addPrimitive(operator.sub, 2)
    pset.addPrimitive(operator.mul, 2)
    pset.addPrimitive(protected_div, 2)
    pset.addEphemeralConstant("rand", lambda: random.uniform(-1, 1))
    pset.renameArguments(ARG0='x')
    pset.renameArguments(ARG1='y')
    
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)
    
    return pset

def evaluate_individual(individual, pset, X_train, X_test, y_train, y_test):
    try:
        func = gp.compile(individual, pset)
        
        X_train_transformed = np.array([func(x, y) for x, y in X_train]).reshape(-1, 1)
        X_test_transformed = np.array([func(x, y) for x, y in X_test]).reshape(-1, 1)
        
        clf = GaussianNB()
        clf.fit(X_train_transformed, y_train)
        y_pred = clf.predict(X_test_transformed)
        
        return accuracy_score(y_test, y_pred),
    except Exception:
        return 0.,

def plot_results(best_individual, pset, X_test, y_test):
    func = gp.compile(best_individual, pset)
    
    x_min, x_max = X_test[:, 0].min() - 1, X_test[:, 0].max() + 1
    y_min, y_max = X_test[:, 1].min() - 1, X_test[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
    
    Z = np.array([func(x, y) for x, y in np.c_[xx.ravel(), yy.ravel()]])
    Z = Z.reshape(xx.shape)
    
    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, levels=[-np.inf, 0, np.inf], colors=['#FFA500', '#ADD8E6'], alpha=0.7)
    
    # Plotting the data points with different colors based on their class
    plt.scatter(X_test[y_test == 0, 0], X_test[y_test == 0, 1], c='#FFA500', edgecolors='k', s=40, label='Class 0')
    plt.scatter(X_test[y_test == 1, 0], X_test[y_test == 1, 1], c='#ADD8E6', edgecolors='k', s=40, label='Class 1')
    
    plt.title('Decision Boundary Visualization', fontsize=16)
    plt.xlabel('x', fontsize=14)
    plt.ylabel('y', fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
def main():
    X_train, X_test, y_train, y_test = generate_circular_data()
    pset = setup_gp()
    
    toolbox = base.Toolbox()
    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=4)
    toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    
    toolbox.register("evaluate", evaluate_individual, pset=pset, 
                     X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
    toolbox.register("select", tools.selTournament, tournsize=3)
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)
    
    population_size = 300
    n_generations = 50
    cxpb = 0.7
    mutpb = 0.3
    
    pop = toolbox.population(n=population_size)
    hof = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("max", np.max)
    
    pop, log = algorithms.eaSimple(pop, toolbox, cxpb, mutpb, n_generations, 
                                   stats=stats, halloffame=hof, verbose=True)
    
    return hof[0], pset, X_train, X_test, y_train, y_test

if __name__ == "__main__":
    best_individual, pset, X_train, X_test, y_train, y_test = main()
    print("\nBest Individual:", best_individual)
    
    func = gp.compile(best_individual, pset)
    X_train_transformed = np.array([func(x, y) for x, y in X_train]).reshape(-1, 1)
    X_test_transformed = np.array([func(x, y) for x, y in X_test]).reshape(-1, 1)
    clf = GaussianNB()
    clf.fit(X_train_transformed, y_train)
    final_accuracy = accuracy_score(y_test, clf.predict(X_test_transformed))
    print(f"\nTest Accuracy: {final_accuracy:.4f}")
    
    plot_results(best_individual, pset, X_test, y_test)