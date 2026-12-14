#ifndef CMGDB_UNIFORM_TREE_LAYOUT_H
#define CMGDB_UNIFORM_TREE_LAYOUT_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <typeinfo>
#include <vector>

#include "PointerGrid.h"

namespace cmgdb_detail {

// A complete depth-k PointerGrid numbers its leaves by the k bits of
// their paths, most significant branch first. At level i the branch is
// a bit of coordinate i % dimension. A pruned or adaptive grid does not
// have this property, even when it has exactly 2^k leaves.
class UniformTreeLayout {
  static constexpr unsigned max_dim = 4;
  using Indices = std::array<uint32_t, max_dim>;

  struct Axis {
    double lower, upper, width, step;
    unsigned bits;
    // The bits of each axis index, placed in their tree path positions.
    // In 1D this is the identity and needs no table.
    std::vector<uint32_t> codes;
  };
  Axis axes_ [ max_dim ];
  unsigned dim_, depth_;

  static bool complete ( const PointerTree & tree, Tree::iterator node,
                         unsigned remaining ) {
    if ( node == tree . end () ) return false;
    if ( remaining == 0 ) return tree . isLeaf ( node );
    return !tree . isLeaf ( node ) &&
      complete ( tree, tree . left ( node ), remaining - 1 ) &&
      complete ( tree, tree . right ( node ), remaining - 1 );
  }

  UniformTreeLayout ( const PointerGrid & grid, unsigned depth )
    : dim_ ( grid . dimension () ), depth_ ( depth ) {
    for ( unsigned d = 0; d < dim_; ++ d ) {
      Axis & a = axes_ [ d ];
      a . lower = grid . bounds () . lower_bounds [ d ];
      a . upper = grid . bounds () . upper_bounds [ d ];
      a . width = a . upper - a . lower;
      a . bits = ( depth + dim_ - 1 - d ) / dim_;
      a . step = std::ldexp ( 1.0, -int ( a . bits ) );
      if ( dim_ == 1 ) continue;
      // At most 2^16 entries per axis for a 32-bit path.
      const unsigned shift = ( depth + dim_ - 1 - d ) % dim_;
      a . codes . resize ( uint32_t ( 1 ) << a . bits );
      for ( uint32_t j = 1; j < a . codes . size (); ++ j ) {
        a . codes [ j ] = ( a . codes [ j >> 1 ] << dim_ ) | ( ( j & 1u ) << shift );
      }
    }
  }

public:
  static std::unique_ptr<UniformTreeLayout> make ( const Grid & grid ) {
    if ( typeid ( grid ) != typeid ( PointerGrid ) ) return nullptr;
    const auto & pg = static_cast<const PointerGrid &> ( grid );
    const uint64_t n = pg . size ();
    if ( n < 2 || ( n & ( n - 1 ) ) || n > ( uint64_t ( 1 ) << 32 ) ||
         pg . dimension () < 1 || pg . dimension () > int ( max_dim ) ||
         pg . tree () . size () != 2 * n - 1 ) return nullptr;
    for ( int d = 0; d < pg . dimension (); ++ d ) {
      const double width = pg . bounds () . upper_bounds [ d ] - pg . bounds () . lower_bounds [ d ];
      if ( pg . periodicity () [ d ] || !( width > 0 ) || !std::isfinite ( width ) )
        return nullptr;
    }
    unsigned depth = 0;
    for ( uint64_t v = n; v > 1; v >>= 1 ) ++ depth;
    if ( !complete ( pg . tree (), pg . tree () . begin (), depth ) ) return nullptr;
    return std::unique_ptr<UniformTreeLayout> ( new UniformTreeLayout ( pg, depth ) );
  }

  unsigned dimension () const { return dim_; }

  void geometry ( uint64_t start, uint64_t stop, double * output ) const {
    Indices coord {};
    uint32_t previous = 0;
    for ( uint64_t v = start; v < stop; ++ v ) {
      // Decode the first id in this chunk, then flip only the path bits
      // changed by the increment (fewer than two on average).
      uint32_t changed = previous ^ uint32_t ( v );
      for ( unsigned i = 0; changed; ++ i, changed >>= 1 ) {
        if ( changed & 1u ) {
          const unsigned d = ( depth_ - 1 - i ) % dim_;
          coord [ d ] ^= uint32_t ( 1 ) << ( i / dim_ );
        }
      }
      previous = uint32_t ( v );
      for ( unsigned d = 0; d < dim_; ++ d ) {
        const Axis & a = axes_ [ d ];
        // Match the two convex combinations in TreeGrid::geometry,
        // including the operand order on the upper face.
        const double l = coord [ d ] * a . step;
        const double u = 1.0 - ( double ( coord [ d ] ) + 1.0 ) * a . step;
        output [ d ] = l * a . upper + ( 1.0 - l ) * a . lower;
        output [ d + dim_ ] = u * a . lower + ( 1.0 - u ) * a . upper;
      }
      output += 2 * dim_;
    }
  }

  struct Range {
    Indices first, last;
    uint64_t count;
  };

  // A closed image [lo, hi] intersects both cells on a splitting plane.
  // The first index is ceil(lo / cell_width) - 1, the last floor(hi /
  // cell_width), both clipped to the grid. Fall back for unusual images.
  bool ranges ( const double * image, Range & range ) const {
    range . count = 1;
    for ( unsigned d = 0; d < dim_; ++ d ) {
      const Axis & a = axes_ [ d ];
      const double l = image [ d ], u = image [ d + dim_ ];
      if ( !std::isfinite ( l ) || !std::isfinite ( u ) || l > u ) return false;
      int64_t lo, hi;
      if ( !cover_interval ( l, u, a . lower, a . width, lo, hi ) ) {
        range . count = 0;
        return true;
      }
      const unsigned shift = phase_bits - a . bits;
      range . first [ d ] = std::max<int64_t> ( 0, lo - 1 ) >> shift;
      range . last [ d ] = std::min ( phase_width - 1, hi ) >> shift;
      range . count *= uint64_t ( range . last [ d ] ) - range . first [ d ] + 1;
    }
    return true;
  }

  // Called only after the normal CSR size and reservation checks.
  template <class Target>
  void append ( const Range & range, std::vector<Target> & edges ) const {
    if ( range . count == 0 ) return;
    if ( dim_ == 1 ) {
      for ( uint64_t id = range . first [ 0 ]; id <= range . last [ 0 ]; ++ id )
        edges . push_back ( static_cast<Target> ( id ) );
      return;
    }
    const size_t start = edges . size ();
    Indices index = range . first;
    while ( true ) {
      uint32_t id = 0;
      for ( unsigned d = 0; d < dim_; ++ d )
        id |= axes_ [ d ] . codes [ index [ d ] ];
      edges . push_back ( id );
      unsigned d = 0;
      while ( d < dim_ && index [ d ] == range . last [ d ] ) {
        index [ d ] = range . first [ d ];
        ++ d;
      }
      if ( d == dim_ ) break;
      ++ index [ d ];
    }
    // Cartesian product order differs from TreeGrid's depth-first order.
    std::sort ( edges . begin () + start, edges . end () );
  }
};

} // namespace cmgdb_detail
#endif
