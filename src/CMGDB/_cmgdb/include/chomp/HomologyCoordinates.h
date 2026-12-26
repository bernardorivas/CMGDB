#ifndef CHOMP_HOMOLOGYCOORDINATES_H
#define CHOMP_HOMOLOGYCOORDINATES_H

#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "chomp/Complex.h"

namespace chomp {

// Solve G H + B Y = Z over F_5. Only H must be unique. B is the incoming
// boundary, G holds the chosen homology generators and Z the image cycles.
inline std::optional<Matrix> HomologyCoordinates(const Matrix& G, const Matrix& B,
                                                 const Matrix& Z) {
  using Row = Matrix::size_type;
  using Column = std::map<Row, Ring>;
  struct Pivot {
    Column chain;
    Column coordinates;  // chain = G * coordinates modulo im B
  };

  const Row rows = G.number_of_rows();
  if (B.number_of_rows() != rows || Z.number_of_rows() != rows) return std::nullopt;
  std::vector<Pivot> pivots(rows);

  auto add = [](Column& column, Row i, Ring value) {
    auto& entry = column[i];
    entry += value;
    if (entry == 0) column.erase(i);
  };
  auto add_column = [&](Column& column, const Matrix& matrix, Row j, Ring factor) {
    for (auto p = matrix.column_begin(j); p != matrix.end(); matrix.column_advance(p))
      add(column, matrix.row(p), factor * matrix.read(p));
  };

  // Cancel the largest row, which strictly decreases at every step.
  // Without coordinates, reduce against the boundary pivots alone.
  auto reduce = [&](Column& chain, Column* coordinates) {
    while (!chain.empty()) {
      const auto& pivot = pivots[chain.rbegin()->first];
      if (pivot.chain.empty() || (!coordinates && !pivot.coordinates.empty())) break;
      const Ring factor = -chain.rbegin()->second / pivot.chain.rbegin()->second;
      for (const auto& [i, value] : pivot.chain) add(chain, i, factor * value);
      if (coordinates)
        for (const auto& [i, value] : pivot.coordinates) add(*coordinates, i, factor * value);
    }
  };

  // A dependent boundary can be discarded. A dependent generator would
  // give two different homology coordinates for the same class.
  for (bool generator : {false, true}) {
    const Matrix& matrix = generator ? G : B;
    for (Row j = 0; j < matrix.number_of_columns(); ++j) {
      Pivot pivot;
      add_column(pivot.chain, matrix, j, 1);
      if (generator) pivot.coordinates.emplace(j, 1);
      reduce(pivot.chain, &pivot.coordinates);
      if (pivot.chain.empty()) {
        if (generator) return std::nullopt;
        continue;
      }
      const Row row = pivot.chain.rbegin()->first;
      pivots[row] = std::move(pivot);
    }
  }

  Matrix H(G.number_of_columns(), Z.number_of_columns());
  for (Row j = 0; j < Z.number_of_columns(); ++j) {
    // Maintain residual = G h - z modulo im B.
    Column residual, h;
    add_column(residual, Z, j, -1);
    reduce(residual, &h);
    if (!residual.empty()) return std::nullopt;

    // Reconstruct from the original columns and check z - G h in im B.
    add_column(residual, Z, j, 1);
    for (const auto& [i, value] : h) {
      add_column(residual, G, i, -value);
      H.write(i, j, value);
    }
    reduce(residual, nullptr);
    if (!residual.empty()) return std::nullopt;
  }
  return H;
}

} // namespace chomp

#endif
