import numpy as np
from itertools import permutations

class Points:

    def __init__(self, max_area, n):
        self.all_points = np.random.randint(0, max_area + 1, size=(n, 2), dtype = int)
        self.create_distance_matrix(n) 

    def create_distance_matrix(self, n):
        self.distance_matrix = np.zeros((n,n), dtype = float)
        for row in range(n):
            for column in range(n):
                dx = self.all_points[row,0] - self.all_points[column,0]
                dy = self.all_points[row,1] - self.all_points[column,1]
                self.distance_matrix[row,column] = (dx**2 + dy**2)**(1/2)


'''
    def brutes_force(self, n):
        self.best_tours = []
        self.opt_max_dist = float("inf")
        for perm in permutations(range(1,n)):
            max_dist = 0
            if perm[0] > perm[-1]:
                continue
            perm = (0,) + perm + (0,)
            for i in range(n):
                current_dist = self.distance_matrix[perm[i], perm[i+1]]
                if current_dist > self.opt_max_dist:
                    break
                if current_dist > max_dist:
                    max_dist = current_dist
            else:
                if max_dist < self.opt_max_dist:
                    self.opt_max_dist = max_dist
                    self.best_tours = [perm]
                else:
                    self.best_tours.append(perm)
        return self.opt_max_dist 
        '''
