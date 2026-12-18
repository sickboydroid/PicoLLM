#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

class Matrix {
 private:
  int n_, m_;
  std::vector<double> a_;

 public:
  void print(int precision = 2) const {
    std::cout << std::fixed << std::setprecision(precision);

    for (int i = 0; i < n_; ++i) {
      std::cout << "[ ";

      for (int j = 0; j < m_; ++j) {
        std::cout << std::setw(8) << (*this)(i, j);

        if (j + 1 < m_)
          std::cout << ' ';
      }

      std::cout << " ]\n";
    }
  }
  // Constructors
  Matrix() : n_(0), m_(0) {
  }

  Matrix(int n, int m, double value = 0.0) : n_(n), m_(m), a_(static_cast<size_t>(n) * m, value) {
    assert(n >= 0 && m >= 0);
  }

  // Identity matrix
  static Matrix identity(int n) {
    Matrix res(n, n);
    for (int i = 0; i < n; ++i)
      res(i, i) = 1.0;
    return res;
  }

  // Dimensions
  int rows() const {
    return n_;
  }
  int cols() const {
    return m_;
  }

  // Element access
  double& operator()(int i, int j) {
    return a_[static_cast<size_t>(i) * m_ + j];
  }

  const double& operator()(int i, int j) const {
    return a_[static_cast<size_t>(i) * m_ + j];
  }

  // Raw data
  double* data() {
    return a_.data();
  }
  const double* data() const {
    return a_.data();
  }

  // Addition
  Matrix operator+(const Matrix& b) const {
    assert(n_ == b.n_ && m_ == b.m_);

    Matrix res(n_, m_);
    const size_t sz = a_.size();

    for (size_t i = 0; i < sz; ++i)
      res.a_[i] = a_[i] + b.a_[i];

    return res;
  }

  Matrix& operator+=(const Matrix& b) {
    assert(n_ == b.n_ && m_ == b.m_);

    for (size_t i = 0; i < a_.size(); ++i)
      a_[i] += b.a_[i];

    return *this;
  }

  // Subtraction
  Matrix operator-(const Matrix& b) const {
    assert(n_ == b.n_ && m_ == b.m_);

    Matrix res(n_, m_);
    const size_t sz = a_.size();

    for (size_t i = 0; i < sz; ++i)
      res.a_[i] = a_[i] - b.a_[i];

    return res;
  }

  Matrix& operator-=(const Matrix& b) {
    assert(n_ == b.n_ && m_ == b.m_);

    for (size_t i = 0; i < a_.size(); ++i)
      a_[i] -= b.a_[i];

    return *this;
  }

  // Matrix multiplication
  Matrix operator*(const Matrix& b) const {
    assert(m_ == b.n_);

    Matrix res(n_, b.m_);

    // i-k-j ordering gives much better cache locality than i-j-k.
    for (int i = 0; i < n_; ++i) {
      for (int k = 0; k < m_; ++k) {
        const double x = (*this)(i, k);

        for (int j = 0; j < b.m_; ++j)
          res(i, j) += x * b(k, j);
      }
    }

    return res;
  }

  // Scalar multiplication
  Matrix operator*(double x) const {
    Matrix res(n_, m_);

    for (size_t i = 0; i < a_.size(); ++i)
      res.a_[i] = a_[i] * x;

    return res;
  }

  Matrix& operator*=(double x) {
    for (double& v : a_)
      v *= x;

    return *this;
  }

  friend Matrix operator*(double x, const Matrix& a) {
    return a * x;
  }

  // Transpose
  Matrix transpose() const {
    Matrix res(m_, n_);

    for (int i = 0; i < n_; ++i)
      for (int j = 0; j < m_; ++j)
        res(j, i) = (*this)(i, j);

    return res;
  }

  // Matrix exponentiation
  Matrix pow(long long e) const {
    assert(n_ == m_);
    assert(e >= 0);

    Matrix base = *this;
    Matrix res = identity(n_);

    while (e > 0) {
      if (e & 1)
        res = res * base;

      base = base * base;
      e >>= 1;
    }

    return res;
  }

  // Fill entire matrix
  void fill(double value) {
    std::fill(a_.begin(), a_.end(), value);
  }
};
