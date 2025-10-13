import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
import numpy as np
import operator
import random
from deap import base, creator, tools, gp, algorithms  # اضافه کردن 'algorithms'

# تابع تقسیم محافظت‌شده
def protected_div(left, right):
    return left / right if right != 0 else 1

# تولید داده‌های مصنوعی
X, y = make_moons(n_samples=500, noise=0.05)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# تعریف مجموعه عملگرها
pset = gp.PrimitiveSet("MAIN", 2)
pset.addPrimitive(operator.add, 2)
pset.addPrimitive(operator.sub, 2)
pset.addPrimitive(operator.mul, 2)
pset.addPrimitive(protected_div, 2)
pset.addEphemeralConstant("rand101", lambda: random.uniform(-1, 1))
pset.renameArguments(ARG0='x', ARG1='y')

# تعریف فیتنس و فرد
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)

toolbox = base.Toolbox()
toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=3)
toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("compile", gp.compile, pset=pset)

# محاسبه Fisher's Score
def fisher_score(X, labels):
    unique_labels = np.unique(labels)
    overall_mean = np.mean(X, axis=0)
    numerator = 0
    denominator = 0
    
    for label in unique_labels:
        cluster_points = X[labels == label]
        cluster_mean = np.mean(cluster_points, axis=0)
        numerator += len(cluster_points) * np.sum((cluster_mean - overall_mean)**2)
        denominator += np.sum((cluster_points - cluster_mean)**2)
    
    return numerator / denominator if denominator != 0 else 0.0

# تابع ارزیابی
def evaluate(individual):
    try:
        func = toolbox.compile(expr=individual)
        new_feature = np.array([func(x[0], x[1]) for x in X_scaled])
        
        # بررسی وجود NaN
        if np.isnan(new_feature).any():
            return (0.0,)
        
        # اضافه کردن ویژگی جدید به داده‌ها
        X_transformed = np.hstack([X_scaled, new_feature.reshape(-1, 1)])
        
        # کاهش ابعاد با PCA
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_transformed)
        
        # خوشه‌بندی با DBSCAN
        dbscan = DBSCAN(eps=0.3, min_samples=5)
        labels = dbscan.fit_predict(X_pca)
        
        # محاسبه Fisher's Score
        score = fisher_score(X_pca, labels)
        return (score,)
    except Exception:
        return (0.0,)

toolbox.register("evaluate", evaluate)
toolbox.register("select", tools.selTournament, tournsize=4)
toolbox.register("mate", gp.cxOnePoint)
toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr, pset=pset)

# محدود کردن ارتفاع درخت
toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=4))
toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=4))

# تابع اصلی
def main():
    random.seed(42)
    population = toolbox.population(n=200)
    hof = tools.HallOfFame(1)
    
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("std", np.std)
    stats.register("min", np.min)
    stats.register("max", np.max)
    
    population, log = algorithms.eaSimple(population, toolbox, cxpb=0.6, mutpb=0.3, ngen=40, stats=stats, halloffame=hof, verbose=True)
    
    print("\nBest Individual:", hof[0])
    print("Fitness:", hof[0].fitness)
    return population, log, hof

if __name__ == "__main__":
    pop, log, hof = main()

# نمایش داده‌ها
plt.scatter(X[y == 0, 0], X[y == 0, 1], c='blue', label='Cluster 1')
plt.scatter(X[y == 1, 0], X[y == 1, 1], c='orange', label='Cluster 2')
plt.legend()
plt.title("Original Data")
plt.show()