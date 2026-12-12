class Vector:
    def __init__(self, data):
        self.data = data
        self.size = len(data)
        self.shape = (len(data), len(data[0]))
    def __repr__(self):
        return f"Vector({self.data})"
    def __add__(self, other):
        return Vector([x+y for x,y in zip(self.data, other.data)])
    def __sub__(self, other):
        return Vector([x-y for x,y in zip(self.data, other.data)])
    def __mul__(self, scalar):
        return Vector([x*scalar for x in self.data])
    def dot(self, other):
        return sum([x*y for x,y in zip(self.data, other.data)])
    def norm(self):
        return sum(x**2 for x in self.data) ** 0.5