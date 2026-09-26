"""Adaptive pair scheduling; edges is updated by the caller after each match."""
from itertools import combinations


def roots(count, edges):
    parent=list(range(count))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for i,j in edges:
        parent[find(i)]=find(j)
    return [find(i) for i in range(count)]


def schedule(count, mode, edges):
    if mode != 'adjacent':
        pairs=combinations(range(count),2) if mode=='all' else ((0,i) for i in range(1,count))
        for i,j in pairs:
            yield i,j,'全图匹配' if mode=='all' else '参考图匹配'
        return
    attempted={tuple(sorted(e)) for e in edges}
    # Finish nearby pairs first, including useful local redundancy.
    for gap in (1,2):
        for i in range(count-gap):
            pair=(i,i+gap)
            if pair not in attempted:
                attempted.add(pair)
                yield *pair,'有序匹配'
    # Only connect distinct components. Re-evaluate after every successful pair;
    # two isolated clusters also need bridging even when every image has points.
    for gap in range(3,count):
        for i in range(count-gap):
            j=i+gap
            connected=roots(count,edges)
            if len(set(connected))==1:
                return
            if (i,j) not in attempted and connected[i]!=connected[j]:
                attempted.add((i,j))
                yield i,j,'全局补配'
