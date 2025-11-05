import numpy as np


class HierarchicalClustering(object):

    def __init__(self, points: np.ndarray):
        self.N, self.D = points.shape
        self.points = points
        self.current_iteration = 0
        self.distances, self.cluster_ids = self.create_distances(points)
        self.clustering = np.zeros((self.N - 1, 4))
        self.cluster_sizes = np.zeros(self.N * 2 - 1)
        self.cluster_sizes[: self.N] = 1
        self.members = {i: {i} for i in range(self.N)}

    def create_distances(self, points: np.ndarray) -> np.ndarray:
        """
        Create the pairwise distance matrix and index map, given points.
            The distance between a cluster and itself should be np.inf
        Args:
            points: N x D numpy array where N is the number of points
        Return:
            distances: N x N numpy array where distances[i][j] is the euclidean distance between points[i, :] and points[j, :].
                       distances[i, i] should always be np.inf in order to calculate the closest clusters more easily
            cluster_ids: (N,) numpy array where index_array[i] gives the cluster id of the i-th column
                         and i-th row of distances. Initially, each point i is assigned cluster id i
        """
        sq = np.sum(self.points ** 2, axis = 1, keepdims = True)
        sq_dist = sq + sq.T - 2 * (self.points @ self.points.T)
        distances = np.sqrt(np.abs(sq_dist))
        np.fill_diagonal(distances, np.inf)
        cluster_ids = np.array([i for i in range(self.N)])

        return distances, cluster_ids

    def iterate(self):
        """
        Performs one iteration of the algorithm
            1. Find the two closest clusters using self.distances (if there are multiple minimums, use the first occurence in flattened array)
            2. Replace first cluster's row and col with the newly combined cluster distances in self.distances,
               ensuring distances[i, i] is still np.inf
            3. Delete second cluster's row and col in self.distances
            4. Update self.cluster_ids where new cluster's id should be self.N + self.current_iteration,
               see definition in `create_distances` for more details
            5. Update self.cluster_sizes, where self.cluster_sizes[i] contains the number of points with cluster id i
            6. Update self.clustering, where
               self.clustering[self.current_iteration] = [first cluster id, second cluster id, distance between first and second clusters, size of new cluster]
            7. Update current_iteration
        Hint:
        You'll need to update self.distances, self.cluster_ids, self.cluster_sizes, self.clustering, and self.current_iteration

        While self.distances and self.cluster_ids only keeps information about the current clusters,
            self.cluster_sizes keep track of sizes for all clusters
        """
        x, y = np.unravel_index(np.argmin(self.distances), self.distances.shape)
        dist = self.distances[x, y]

        idx, idy = self.cluster_ids[x], self.cluster_ids[y]
        sizex, sizey = self.cluster_sizes[idx], self.cluster_sizes[idy]

        self.distances[x] = np.minimum(self.distances[y], self.distances[x])
        self.distances[:, x] = np.minimum(self.distances[:, y], self.distances[:, x])
        self.distances[x, x] = np.inf

        self.distances = np.delete(self.distances, y, axis = 0)
        self.distances = np.delete(self.distances, y, axis = 1)
        
        new_id = self.N + self.current_iteration
        self.cluster_sizes[new_id] = sizex + sizey

        new_member = self.members[idx] | self.members[idy]
        self.members[new_id] = new_member
        del self.members[idx]
        del self.members[idy]

        self.clustering[self.current_iteration] = [idx, idy, dist, self.cluster_sizes[new_id]]

        self.cluster_ids[x] = new_id
        self.cluster_ids = np.delete(self.cluster_ids, y)
        self.current_iteration += 1


    def fit(self):
        """
        Fits the model on the dataset by calling `iterate`.
        Each call of `iterate` should combine two clusters, logging what was combined in self.clustering
        """
        for _ in range(self.N - 1):
            self.iterate()

    
    def iterate_until(self, stop):
        """
        Fits the model for stop iterations
        Use this after running fit to find an optimal iteration count
        """
        for _ in range(stop):
            self.iterate()
