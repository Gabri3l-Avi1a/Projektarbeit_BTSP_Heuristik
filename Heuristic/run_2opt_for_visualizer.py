


def solve_two_opt(points, n, seed):
    points.random_tour(n)
    points.update_max(n)
    points.steps = [(list(points.tour), points.max_edge)]
    while True:
        count = 0
        improved = False
        while count < n:
            if points.opt(n, count) == True:
                points.update_max(n)
                points.steps.append((list(points.tour), points.max_edge))
                improved = True
                break
            else:
                count += 1

        if improved == False:
            break

def draw_tour(points, ax, n):
    for point in points.all_points:
        ax.plot(point[0], point[1], "bo")

    def connectpoints(p1, p2, c):
        x1, x2 = p1[0], p2[0]
        y1, y2 = p1[1], p2[1]
        ax.plot([x1,x2],[y1,y2],f"{c}-")

    for i in range(n):
        connectpoints(points.all_points[points.tour[i]], points.all_points[points.tour[i + 1]], "k")

    connectpoints(points.all_points[points.tour[points.max_edge]], points.all_points[points.tour[points.max_edge + 1]], "r")
