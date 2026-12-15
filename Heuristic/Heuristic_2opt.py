import random as rd
from Points import Points

class TwoOpt(Points):

    def random_tour(self,n):
        rest = list(range(1, n))
        rd.shuffle(rest)
        self.tour = [0,] + rest + [0,]
        self.max_dist = 0
        for i in range(n):
            current_dist = self.distance_matrix[self.tour[i], self.tour[i+1]]
            if current_dist > self.max_dist:
                self.max_dist = current_dist

    def update_max(self, n):
        self.max_dist = 0
        for i in range(n):
            d = self.distance_matrix[self.tour[i], self.tour[i + 1]]
            if d > self.max_dist:   
                self.max_dist = d
                self.max_edge = i

    def opt(self, n, new_edge):
        low, high = min(self.max_edge, new_edge), max(self.max_edge, new_edge)
        if high - low > 1 and not (low == 0 and high == n-1):
            a, b = self.tour[low], self.tour[low + 1]
            c, d = self.tour[high], self.tour[high + 1]
            if self.distance_matrix[a,c] < self.max_dist and self.distance_matrix[b,d] < self.max_dist:
                self.tour[low + 1:high + 1] = self.tour[low + 1:high + 1][::-1]
                return True
            else:
                return False
