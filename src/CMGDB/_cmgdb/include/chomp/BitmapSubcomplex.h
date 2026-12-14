// BitmapSubcomplex.h
// Shaun Harker
// 9/16/11

#ifndef CHOMP_BITMAPSUBCOMPLEX_H 
#define CHOMP_BITMAPSUBCOMPLEX_H

#include <algorithm>
#include <limits>
#include "chomp/Complex.h"

#include "boost/foreach.hpp"

namespace chomp {
  
class BitmapSubcomplex : public Complex {
public:
  using Complex::boundary;
  using Complex::coboundary;
  using Cell = Index;
  // Base cell IDs already form a contiguous interval in each degree. A
  // complete subcomplex keeps those IDs, without a duplicate hash table.
  Cell indexToCell(Index i, int d) const {
    return to_base_[d].empty() ? i : to_base_[d][i];
  }
  Index cellToIndex(Cell cell, int d) const {
    if (d < 0 || d > dimension()) return 0;
    const auto& local = from_base_[d];
    if (!local.empty())
      return cell < local.size() ? std::min(local[cell], size(d)) : size(d);
    const auto& ids = to_base_[d];
    if (ids.empty()) return std::min(cell, size(d));
    const auto it = std::lower_bound(ids.begin(), ids.end(), cell);
    return it == ids.end() || *it != cell ? size(d) : static_cast<Index>(it - ids.begin());
  }
  void insertCell(Cell cell, int d) {
    insert(cell, d);
    if (cellToIndex(cell, d) != size(d)) return;
    auto& local = from_base_[d];
    auto& ids = to_base_[d];
    if (local.empty()) {
      local.assign(base().size(d), std::numeric_limits<Index>::max());
      for (Index i = 0; i < ids.size(); ++i) local[ids[i]] = i;
    }
    local[cell] = sizes_[d]++;
    ids.push_back(cell);
  }
  virtual void boundary ( Chain * output, const Index input, int dim ) const;
  virtual void coboundary ( Chain * output, const Index input, int dim ) const;
  const Complex & full ( void ) const;
  void include ( Chain * output, const Chain & input ) const;
  Chain include ( const Chain & input ) const;  
  void project ( Chain * output, const Chain & input ) const;  
  Chain project ( const Chain & input ) const;  
  void initialize ( Complex & base, bool full = true );
  void erase ( const Cell cell, int d );
  void insert ( const Cell cell, int d );
  void finalize ( void );
  BitmapSubcomplex ( Complex & base );
  BitmapSubcomplex ( Complex & b, bool flag );
  const Complex & base ( void ) const;
private:
  Complex * base_;
  std::vector<std::vector<Index>> to_base_, from_base_;
  bool identity_ = false;
  void projectInPlace(Chain* chain) const {
    auto& terms = (*chain)();
    const int d = chain->dimension();
    size_t kept = 0;
    for (const auto& t : terms) {
      if (pattern_[d][t.index()])
        terms[kept++] = Term(cellToIndex(t.index(), d), t.coef());
    }
    terms.resize(kept);
  }
  std::vector<std::vector<bool> > pattern_;
};

/***************
 * DEFINITIONS *
 ***************/

inline void BitmapSubcomplex::boundary (Chain * output, 
                                       const Index input, 
                                       int dim ) const {
  Cell c = indexToCell ( input, dim );
  if ((*output)().empty()) {
    base().boundary(output, c, dim);
    if (!identity_) projectInPlace(output);
  } else {
    project(output, base().boundary(c, dim));
  }
}

inline void BitmapSubcomplex::coboundary (Chain * output, 
                                         const Index input, 
                                         int dim ) const {
  Cell c = indexToCell ( input, dim );
  if ((*output)().empty()) {
    base().coboundary(output, c, dim);
    if (!identity_) projectInPlace(output);
  } else {
    project(output, base().coboundary(c, dim));
  }
}

inline const Complex & BitmapSubcomplex::full ( void ) const {
  return base ();
}

inline void BitmapSubcomplex::include ( Chain * output, 
                                 const Chain & input ) const {
  int dim = input . dimension ();
  output -> dimension () = dim;
  BOOST_FOREACH ( Term term, input () ) {
    term . index () = indexToCell ( term . index (), dim );
    (*output) += term;
  }
}

inline Chain BitmapSubcomplex::include ( const Chain & input ) const {
  Chain output; include( &output, input); return output;
}

inline void BitmapSubcomplex::project (Chain * output, 
                                      const Chain & input ) const {
  int d = input . dimension ();
  output -> dimension () = d;
  BOOST_FOREACH ( const Term & t, input () ) {
    //std::cout << "Bitsubcomplex, t .index() " << t . index () << "\n";
    //std::cout << "                pattern_ [ " << d << "] . size () = " 
    //   << pattern_ [ d ] . size () << "\n";
    if ( pattern_ [ d ] [ t . index () ] ) {
      Index i = cellToIndex ( t . index (), d );
      (*output) += Term ( i, t . coef () );
    }
  }
}

inline Chain BitmapSubcomplex::project ( const Chain & input ) const {
  Chain output; project( &output, input); return output;
}

inline void BitmapSubcomplex::initialize ( Complex & b, bool bit ) {
  //std::cout << "BitmapSubcomplex: initializing " << this << 
  // " from " << &b << "\n";
  base_ = &b;
  dimension () = base () . dimension ();
  identity_ = false;
  sizes_.assign(dimension() + 1, 0);
  to_base_.assign(dimension() + 1, {});
  from_base_.assign(dimension() + 1, {});
  pattern_.assign(dimension() + 1, {});
  for ( int d = 0; d <= dimension (); ++ d ) {
    pattern_ [ d ] . resize ( base () . size ( d ), bit );
  }
}

inline void BitmapSubcomplex::erase ( const Cell cell, int d ) {
  identity_ = false;
  pattern_ [ d ] [ cell ] = false;
}

inline void BitmapSubcomplex::insert ( const Cell cell, int d ) {
  identity_ = false;
  pattern_ [ d ] [ cell ] = true;
}

inline void BitmapSubcomplex::finalize ( void ) {
  identity_ = true;
  for (int d = 0; d <= dimension(); ++d) {
    const auto& bits = pattern_[d];
    const Index count = std::count(bits.begin(), bits.end(), true);
    sizes_[d] = count;
    auto& ids = to_base_[d];
    auto& local = from_base_[d];
    ids.clear();
    local.clear();
    if (count == bits.size()) continue;
    identity_ = false;
    if (count == 0) continue;
    // Sparse exit sets need only their sorted IDs. Dense pairs also get
    // direct inverse lookup for the projection in every incidence call.
    ids.reserve(count);
    if (count > bits.size() / 16) local.assign(bits.size(), std::numeric_limits<Index>::max());
    for (Index i = 0; i < bits.size(); ++i) {
      if (!bits[i]) continue;
      if (!local.empty()) local[i] = ids.size();
      ids.push_back(i);
    }
  }
}

inline BitmapSubcomplex::BitmapSubcomplex ( Complex & b ) {
  initialize ( b, true );
}

inline BitmapSubcomplex::BitmapSubcomplex ( Complex & b, bool flag ) {
  initialize ( b, flag );
}

inline const Complex & BitmapSubcomplex::base ( void ) const {
  return *base_;
}

} // namespace chomp

#endif
