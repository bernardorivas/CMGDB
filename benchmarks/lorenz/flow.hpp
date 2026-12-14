#pragma once
struct Point {
  double x, y, z;
};

inline Point rhs(Point p) {
  return {10. * (p.y - p.x), p.x * (28. - p.z) - p.y, p.x * p.y - (8. / 3.) * p.z};
}
inline Point add(Point p, double h, Point v) {
  return {p.x + h * v.x, p.y + h * v.y, p.z + h * v.z};
}
inline Point flow_h(Point p, int steps, double h) {
  for (int k = 0; k < steps; ++k) {
    Point a = rhs(p), b = rhs(add(p, .5 * h, a)), c = rhs(add(p, .5 * h, b)), d = rhs(add(p, h, c));
    Point sum = {a.x + 2 * b.x + 2 * c.x + d.x, a.y + 2 * b.y + 2 * c.y + d.y,
                 a.z + 2 * b.z + 2 * c.z + d.z};
    p = add(p, h / 6., sum);
  }
  return p;
}
inline Point flow(Point p, int steps) { return flow_h(p, steps, .00125); }
