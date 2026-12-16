import unicodedata


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x, y):
        par_x, par_y = self.find(x), self.find(y)
        if par_x == par_y:
            return
        if self.size[par_x] <= self.size[par_y]:
            self.parent[par_x] = par_y
            self.size[par_y] += self.size[par_x]
        else:
            self.parent[par_y] = par_x
            self.size[par_x] += self.size[par_y]


def punctuation_only(text: str) -> bool:
    chars = [ch for ch in text if not ch.isspace()]
    return not chars or all(unicodedata.category(ch)[0] in "PS" for ch in chars)
