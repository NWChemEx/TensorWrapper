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

#include "export_dsl.hpp"
#include <tensorwrapper/dsl/pairwise_parser.hpp>

namespace tensorwrapper {
namespace dsl {
namespace {

using op_type = Expression::op_type;

/** @brief The labels of the tensor @p expr evaluates to, absent other context.
 *
 *  Addition, subtraction, and scaling keep the labels of their operands, so
 *  the labels are those of the first leaf.
 *
 *  @throw std::runtime_error if @p expr is (or starts with) a product.
 */
const Expression::label_type& natural_labels(const Expression& expr) {
    switch(expr.op()) {
        case op_type::leaf: return expr.labels();
        case op_type::add:
        case op_type::subtract: return natural_labels(expr.lhs());
        case op_type::scale: return natural_labels(expr.rhs());
        default:
            throw std::runtime_error(
              "A product of products is not supported. Assign the inner "
              "product to an intermediate tensor first.");
    }
}

} // namespace

void evaluate(Tensor::labeled_type& out, const Expression& expr) {
    // N.b. the temporaries are default-constructed Tensors, not clones of
    // out.object() like in PairwiseParser. The DSL operations never read the
    // state of the tensor they assign to, so cloning would only copy data.
    switch(expr.op()) {
        case op_type::leaf: {
            const auto& t = expr.tensor();
            PairwiseParser{}.dispatch(out, t(expr.labels()));
            return;
        }
        case op_type::add:
        case op_type::subtract: {
            Tensor a, b;
            auto labels = out.labels();
            auto la     = a(labels);
            auto lb     = b(labels);
            evaluate(la, expr.lhs());
            evaluate(lb, expr.rhs());
            if(expr.op() == op_type::add)
                out.object().addition_assignment(labels, la, lb);
            else
                out.object().subtraction_assignment(labels, la, lb);
            return;
        }
        case op_type::scale: {
            Tensor a;
            auto la = a(out.labels());
            evaluate(la, expr.rhs());
            out.object().scalar_multiplication(out.labels(), expr.scalar(), la);
            return;
        }
        case op_type::multiply: {
            // A leaf operand is permuted to out's labels when it can be (as
            // in PairwiseParser), other operands keep their own labels
            auto operand_labels = [&](const Expression& operand) {
                if(operand.op() == op_type::leaf) return out.labels();
                return Tensor::label_type(natural_labels(operand));
            };
            Tensor a, b;
            auto la = a(operand_labels(expr.lhs()));
            auto lb = b(operand_labels(expr.rhs()));
            evaluate(la, expr.lhs());
            evaluate(lb, expr.rhs());
            out.object().multiplication_assignment(out.labels(), la, lb);
            return;
        }
    }
}

} // namespace dsl

void export_dsl(py_module_reference m) {
    using dsl::Expression;
    using pointer = std::shared_ptr<Expression>;
    using op_type = Expression::op_type;

    auto binary = [](op_type op) {
        return [op](pointer lhs, pointer rhs) {
            return std::make_shared<Expression>(op, lhs, rhs);
        };
    };
    auto scale = [](pointer self, double scalar) {
        return std::make_shared<Expression>(scalar, self);
    };

    py_class_type<Expression, pointer>(
      m, "Expression",
      "A labeled tensor expression, e.g., A['i,j'] + B['i,j']. Assign it to a "
      "labeled tensor to evaluate it, e.g., C['i,j'] = A['i,j'] + B['i,j'].")
      .def("__add__", binary(op_type::add))
      .def("__sub__", binary(op_type::subtract))
      .def("__mul__", binary(op_type::multiply))
      .def("__mul__", scale)
      .def("__rmul__", scale);
}

} // namespace tensorwrapper
