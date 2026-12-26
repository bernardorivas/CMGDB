#include <cassert>
#include "chomp/HomologyCoordinates.h"

using namespace chomp;

int main() {
  // Degree one of the 11-cube example. e1 and e3 differ by a boundary.
  Matrix G(3, 2), B(3, 1), Z(3, 2);
  G.write(2, 0, 1);
  G.write(1, 1, 1);
  B.write(0, 0, 1);
  B.write(2, 0, -1);
  Z.write(0, 0, 1);
  Z.write(1, 1, 1);
  const auto identity = HomologyCoordinates(G, B, Z);
  assert(identity && identity->size() == 2);
  assert(identity->read(0, 0) == 1 && identity->read(1, 1) == 1);

  // Redundant boundaries, a pivot of two, and a rectangular map with a pure boundary image.
  Matrix boundaries(3, 3), basis(3, 2), images(3, 3);
  boundaries.write(0, 0, 2);
  boundaries.write(2, 0, -2);
  boundaries.write(0, 1, -1);
  boundaries.write(2, 1, 1);
  basis.write(1, 0, 2);
  basis.write(1, 1, 1);
  basis.write(2, 1, 1);
  images.write(0, 0, 2);
  images.write(1, 1, 1);
  images.write(0, 2, 1);
  images.write(2, 2, -1);
  const auto H = HomologyCoordinates(basis, boundaries, images);
  assert(H && H->number_of_rows() == 2 && H->number_of_columns() == 3);
  assert(H->size() == 3);
  assert(H->read(0, 0) == Ring(-1) && H->read(1, 0) == 2);
  assert(H->read(0, 1) == Ring(-2));

  // A missing pivot leaves a residual even with no homology generators.
  Matrix none(3, 0);
  assert(!HomologyCoordinates(G, none, Z));
  assert(!HomologyCoordinates(none, B, Z));
  const auto zero = HomologyCoordinates(none, B, B);
  assert(zero && zero->number_of_rows() == 0 && zero->number_of_columns() == 1);
  assert(!HomologyCoordinates(G, Matrix(2, 0), Z));
  assert(!HomologyCoordinates(G, B, Matrix(2, 1)));
  Matrix partial = G;
  partial.write(0, 1, 1);
  assert(!HomologyCoordinates(G, none, partial));

  // Independent as chains, dependent modulo B. Even zero has ambiguous coordinates.
  Matrix ambiguous(3, 2);
  ambiguous.write(0, 0, 1);
  ambiguous.write(2, 1, 1);
  assert(!HomologyCoordinates(ambiguous, B, Matrix(3, 1)));
}
