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
