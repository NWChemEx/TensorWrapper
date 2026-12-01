/*
 * Copyright 2026 NWChemEx-Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once
#include "../export_tensorwrapper.hpp"
#include <memory>
#include <string>
#include <tensorwrapper/tensor/tensor.hpp>

namespace tensorwrapper {
namespace dsl {

/** @brief One node of a labeled tensor expression built from Python.
 *
 *  The C++ DSL builds its abstract syntax tree (AST) out of expression
 *  templates, so the shape of the AST is part of its type. Python can not
 *  instantiate templates, so the Python DSL builds the AST at runtime out of
 *  Expression objects instead. Each Expression is a leaf (a labeled tensor),
 *  a binary operation on two Expressions, or a scaling of an Expression by a
 *  floating-point value.
 *
 *  A leaf holds a reference to the Python object wrapping its tensor. This
 *  keeps the tensor alive for as long as the Expression is, which makes it
 *  safe to use temporaries, e.g., `Tensor(arr)['i,j']`, in an expression.
 */
class Expression {
public:
    /// The kinds of nodes an Expression can be
    enum class op_type { leaf, add, subtract, multiply, scale };

    /// Type used to hold the children of *this
    using const_pointer = std::shared_ptr<const Expression>;

    /// Type of the dummy indices, as a string
    using label_type = std::string;

    /** @brief Makes a leaf for @p tensor labeled with @p labels.
     *
     *  @param[in] tensor A Python object wrapping a Tensor.
     *  @param[in] labels The dummy indices for the modes of @p tensor.
     *
     *  @throw None No throw guarantee.
     */
    Expression(py::object tensor, label_type labels) noexcept :
      m_op_(op_type::leaf),
      m_tensor_(std::move(tensor)),
      m_labels_(std::move(labels)) {}

    /** @brief Makes a node for the binary operation @p op.
     *
     *  @param[in] op The operation. Must be add, subtract, or multiply.
     *  @param[in] lhs The left operand.
     *  @param[in] rhs The right operand.
     *
     *  @throw None No throw guarantee.
     */
    Expression(op_type op, const_pointer lhs, const_pointer rhs) noexcept :
      m_op_(op), m_lhs_(std::move(lhs)), m_rhs_(std::move(rhs)) {}

    /** @brief Makes a node for scaling @p rhs by @p scalar.
     *
     *  @param[in] scalar The value to scale @p rhs by.
     *  @param[in] rhs The expression being scaled.
     *
     *  @throw None No throw guarantee.
     */
    Expression(double scalar, const_pointer rhs) noexcept :
      m_op_(op_type::scale), m_rhs_(std::move(rhs)), m_scalar_(scalar) {}

    /// The kind of node *this is
    op_type op() const noexcept { return m_op_; }

    /// The tensor of a leaf. Throws if *this is not a leaf.
    const Tensor& tensor() const { return m_tensor_.cast<const Tensor&>(); }

    /// The dummy indices of a leaf
    const label_type& labels() const noexcept { return m_labels_; }

    /// The left operand of a binary operation
    const Expression& lhs() const noexcept { return *m_lhs_; }

    /// The right operand of a binary operation, or the scaled expression
    const Expression& rhs() const noexcept { return *m_rhs_; }

    /// The value of a scale node
    double scalar() const noexcept { return m_scalar_; }

private:
    /// The kind of node *this is
    op_type m_op_;

    /// The Python object wrapping the tensor of a leaf
    py::object m_tensor_;

    /// The dummy indices of a leaf
    label_type m_labels_;

    /// The left operand of a binary operation
    const_pointer m_lhs_;

    /// The right operand of a binary operation, or the scaled expression
    const_pointer m_rhs_;

    /// The value of a scale node
    double m_scalar_ = 0.0;
};

/** @brief Evaluates @p expr and assigns the result to @p out.
 *
 *  This is the runtime version of dsl::PairwiseParser and follows it branch
 *  for branch. Like PairwiseParser, it may change the labels of @p out (when
 *  @p expr is a leaf whose labels are not a permutation of @p out's labels).
 *
 *  A product nested inside another product (e.g., `A * B * C`) is not
 *  supported, because the labels of the intermediate are ambiguous (they could
 *  denote a Hadamard product or a contraction).
 *
 *  @param[in,out] out The labeled tensor the result is assigned to.
 *  @param[in] expr The expression to evaluate.
 *
 *  @throw std::runtime_error if @p expr contains a product of a product, or if
 *                            the labels in @p expr are inconsistent. Weak
 *                            throw guarantee.
 */
void evaluate(Tensor::labeled_type& out, const Expression& expr);

} // namespace dsl

void export_dsl(py_module_reference m);

} // namespace tensorwrapper
