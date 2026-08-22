""" 线条切分

    作者：陈禹
    创建时间：04/07/2022
"""

from shapely.geometry import LineString, Point
import math


def cut_by_point(line: LineString, point: Point):
    """ 按点坐标切分一条线
        参考：https://stackoverflow.com/questions/50332273/shapely-split-linestring-at-arbitrary-point-along-edge
    """
    assert isinstance(line, LineString), 'line must be a object of shapely.geometry.LineString.'
    assert isinstance(point, Point), 'point must be a object of shapely.geometry.Point.'
    distance = line.project(point)
    segs, meta = cut_by_distance(line, distance)
    return segs, meta


def cut_by_distance(line: LineString, distance: float):
    """ 按距离切分一条线
        参考：https://shapely.readthedocs.io/en/latest/manual.html#python-geo-interface
    """
    assert isinstance(line, LineString), 'line must be a object of shapely.geometry.LineString.'
    if distance <= 0.0 or distance >= line.length:
        return [LineString(line)], (len(line.coords) - 1, False, (0, 0))
    coords = list(line.coords)
    for i, p in enumerate(coords):
        pd = LineString(coords[:i + 1]).length if i > 0 else 0
        if pd == distance:
            return [LineString(coords[:i + 1]), LineString(coords[i:])], (i, False, (coords[i][0], coords[i][1]))
        if pd > distance:
            cp = line.interpolate(distance)
            return [LineString(coords[:i] + [(cp.x, cp.y)]),
                    LineString([(cp.x, cp.y)] + coords[i:])], (i, True, (cp.x, cp.y))


# def distance_from_point_to_line(line: LineString, point: Point):
#     """ 点到一条线的最近距离 """
#     assert isinstance(line, LineString), 'line must be a object of shapely.geometry.LineString.'
#     assert isinstance(point, Point), 'point must be a object of shapely.geometry.Point.'
#     distance = line.project(point)
#     cp = line.interpolate(distance)
#     distance = math.sqrt(math.pow(cp.x - point.x, 2) + math.pow(cp.y - point.y, 2))
#     return distance
