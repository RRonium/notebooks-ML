import math
class Matrix:
    def __init__(self, data):
        self.data = [list(row) for row in data]
        self.rows = len(self.data)
        self.cols = len(self.data[0])
        self.shape = (self.rows, self.cols)

    def __repr__(self):
        rows_str = "\n  ".join(str(row) for row in self.data)
        return f"Matrix({self.shape}):\n  {rows_str}"

    def __add__(self, other):
        return Matrix([
            [self.data[i][j] + other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def __sub__(self, other):
        return Matrix([
            [self.data[i][j] - other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def scalar_multiply(self, scalar):
        return Matrix([
            [self.data[i][j] * scalar for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def element_wise_multiply(self, other):
        return Matrix([
            [self.data[i][j] * other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def matmul(self, other):
        return Matrix([
            [
                sum(self.data[i][k] * other.data[k][j] for k in range(self.cols))
                for j in range(other.cols)
            ]
            for i in range(self.rows)
        ])

    def transpose(self):
        return Matrix([
            [self.data[j][i] for j in range(self.rows)]
            for i in range(self.cols)
        ])

    def determinant(self):
        if self.shape == (1, 1):
            return self.data[0][0]
        if self.shape == (2, 2):
            return self.data[0][0] * self.data[1][1] - self.data[0][1] * self.data[1][0]
        det = 0
        for j in range(self.cols):
            minor = Matrix([
                [self.data[i][k] for k in range(self.cols) if k != j]
                for i in range(1, self.rows)
            ])
            det += ((-1) ** j) * self.data[0][j] * minor.determinant()
        return det

    def inverse_2x2(self):
        det = self.determinant()
        if det == 0:
            raise ValueError("Matrix is singular, no inverse exists")
        return Matrix([
            [self.data[1][1] / det, -self.data[0][1] / det],
            [-self.data[1][0] / det, self.data[0][0] / det]
        ])

    @staticmethod
    def identity(n):
        return Matrix([
            [1 if i == j else 0 for j in range(n)]
            for i in range(n)
        ])

    def rotation_2d(theta):
        c, s = math.cos(theta), math.sin(theta)
        return [[c, -s], [s, c]]

    def scaling_2d(sx, sy):
        return [[sx, 0], [0, sy]]

    def shearing_2d(kx, ky):
        return [[1, kx], [ky, 1]]

    def reflection_x():
        return [[1, 0], [0, -1]]

    def reflection_y():
        return [[-1, 0], [0, 1]]

    def mat_vec_mul(matrix, vector):
        return Matrix([
            sum(matrix[i][j] * vector[j] for j in range(len(vector)))
            for i in range(len(matrix))
        ])
    def eigenvalues_2x2(matrix):
        a, b = matrix[0]
        c, d = matrix[1]
        trace = a + d
        det = a * d - b * c
        discriminant = trace ** 2 - 4 * det
        if discriminant < 0:
            real = trace / 2
            imag = (-discriminant) ** 0.5 / 2
            return (complex(real, imag), complex(real, -imag))
        sqrt_disc = discriminant ** 0.5
        return ((trace + sqrt_disc) / 2, (trace - sqrt_disc) / 2)

    def eigenvector_2x2(matrix, eigenvalue):
        a, b = matrix[0]
        c, d = matrix[1]
        if abs(b) > 1e-10:
            v = [b, eigenvalue - a]
        elif abs(c) > 1e-10:
            v = [eigenvalue - d, c]
        else:
            if abs(a - eigenvalue) < 1e-10:
                v = [1, 0]
            else:
                v = [0, 1]
        mag = (v[0] ** 2 + v[1] ** 2) ** 0.5
        return Matrix([v[0] / mag, v[1] / mag])