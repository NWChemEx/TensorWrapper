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

/** @file floating_point_conversion.hpp
 *
 *  Utilities for working with tensors whose floating-point types are only
 *  known at runtime, e.g., doubles or uncertain types.
 *
 *  Tensors of different floating-point types can not be combined. These
 *  utilities support the common case where some tensors of a set hold
 *  doubles (e.g., inputs which have no uncertainty) and the rest hold another
 *  type: the tensors holding doubles are converted to the type of the others,
 *  using WTF's wtf::buffer::convert_to with the Constructible policy. Any
 *  other combination of types is an error.
 */
#pragma once
#include <optional>
#include <span>
#include <tensorwrapper/buffer/contiguous.hpp>
#include <tensorwrapper/tensor/tensor.hpp>
#include <type_traits>

namespace tensorwrapper::utilities {

/** @brief Does @p t hold elements of type @p FloatType?
 *
 *  @tparam FloatType The floating-point type to check for.
 *
 *  @param[in] t The tensor whose elements are checked.
 *
 *  @return True if the elements of @p t are of type @p FloatType and false
 *          otherwise.
 *
 *  @throw std::runtime_error if @p t does not have a contiguous buffer, e.g.,
 *                            because it is default constructed. Strong throw
 *                            guarantee.
 */
template<typename FloatType>
bool holds_type(const Tensor& t) {
    auto kernel = [](auto values) {
        using float_type =
          std::remove_cv_t<typename decltype(values)::value_type>;
        return std::is_same_v<float_type, FloatType>;
    };
    const auto& buffer = buffer::make_contiguous(t.buffer());
    return buffer::visit_contiguous_buffer(kernel, buffer);
}

/** @brief Does @p t hold doubles?
 *
 *  @param[in] t The tensor whose elements are checked.
 *
 *  @return True if the elements of @p t are doubles and false otherwise.
 *
 *  @throw std::runtime_error if @p t does not have a contiguous buffer.
 *                            Strong throw guarantee.
 */
inline bool holds_doubles(const Tensor& t) { return holds_type<double>(t); }

/** @brief Picks the tensor whose floating-point type a set of tensors is
 *         used in, when there is only one tensor.
 *
 *  @param[in] t The tensor.
 *
 *  @return @p t, by read-only reference.
 *
 *  @throw None No throw guarantee.
 */
inline const Tensor& type_guide(const Tensor& t) noexcept { return t; }

/** @brief Picks the tensor whose floating-point type a set of tensors is
 *         used in.
 *
 *  @tparam Args The types of the remaining tensors. Each must be Tensor.
 *
 *  @param[in] t The first tensor.
 *  @param[in] ts The remaining tensors.
 *
 *  @return The first tensor which does not hold doubles, or, if they all
 *          hold doubles, the last one. The other tensors are converted to
 *          its type with AsTypeOf.
 *
 *  @throw std::runtime_error if a tensor which is checked does not have a
 *                            contiguous buffer. Strong throw guarantee.
 */
template<typename... Args>
const Tensor& type_guide(const Tensor& t, const Args&... ts) {
    return holds_doubles(t) ? type_guide(ts...) : t;
}

/** @brief A tensor, converted to the floating-point type of another one.
 *
 *  The tensor is used as is if it already has the type, so it is only copied
 *  when it must be converted. Otherwise it must hold doubles, each of which
 *  is explicitly converted to the new type. For uncertain types, the
 *  resulting elements have no uncertainty.
 *
 *  The tensor being converted must outlive *this.
 *
 *  @note This conversion is not always exact. If the new type is less
 *        precise than double, e.g., float or an uncertain type built on
 *        float, each double is narrowed and may lose precision.
 */
class AsTypeOf {
public:
    /// Type of the tensors
    using tensor_type = Tensor;

    /// Type of a read-only reference to a tensor
    using const_tensor_reference = const tensor_type&;

    /** @brief Converts @p t to the floating-point type of @p like.
     *
     *  @param[in] t The tensor to convert.
     *  @param[in] like The tensor whose floating-point type @p t is
     *                  converted to.
     *
     *  @throw std::runtime_error if @p t has neither the type of @p like
     *                            nor double, or if either tensor does not
     *                            have a contiguous buffer. Strong throw
     *                            guarantee.
     */
    AsTypeOf(const_tensor_reference t, const_tensor_reference like);

    /** @brief The converted tensor.
     *
     *  @return @p t, if it already had the type of @p like, or the converted
     *          copy of @p t otherwise.
     *
     *  @throw None No throw guarantee.
     */
    const_tensor_reference get() const noexcept {
        return m_converted_ ? *m_converted_ : *m_pt_;
    }

private:
    /// The tensor being converted
    const tensor_type* m_pt_;

    /// The converted copy of *m_pt_, if it needed to be converted
    std::optional<tensor_type> m_converted_;
};

/** @brief The elements of @p t, which are of type @p FloatType.
 *
 *  The elements are in the order they are stored, which is row-major. This
 *  is a convenience wrapper around buffer::get_raw_data.
 *
 *  @tparam FloatType The type of the elements of @p t.
 *
 *  @param[in] t The tensor whose elements are returned. Must outlive the
 *               returned span.
 *
 *  @return A read-only view of the elements of @p t.
 *
 *  @throw std::runtime_error if @p t does not have a contiguous buffer, or if
 *                            the elements of @p t are not of type
 *                            @p FloatType. Strong throw guarantee.
 */
template<typename FloatType>
std::span<const FloatType> elements(const Tensor& t) {
    return buffer::get_raw_data<FloatType>(buffer::make_contiguous(t.buffer()));
}

} // namespace tensorwrapper::utilities
