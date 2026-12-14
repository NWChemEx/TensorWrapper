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

#include <stdexcept>
#include <tensorwrapper/utilities/floating_point_conversion.hpp>
#include <tensorwrapper/utilities/make_tensor.hpp>
#include <vector>

namespace tensorwrapper::utilities {

AsTypeOf::AsTypeOf(const_tensor_reference t, const_tensor_reference like) :
  m_pt_(&t) {
    const auto& buffer = buffer::make_contiguous(t.buffer());

    auto like_kernel = [&](auto like_values) {
        using float_type =
          std::remove_cv_t<typename decltype(like_values)::value_type>;

        auto t_kernel = [&](auto t_values) {
            using t_type =
              std::remove_cv_t<typename decltype(t_values)::value_type>;
            if constexpr(std::is_same_v<t_type, double> &&
                         !std::is_same_v<float_type, double>) {
                std::vector<float_type> elements;
                elements.reserve(t_values.size());
                for(const auto x : t_values) elements.push_back(float_type(x));
                const auto& shape = buffer.shape();
                std::vector<std::size_t> extents;
                for(std::size_t i = 0; i < shape.rank(); ++i)
                    extents.push_back(shape.extent(i));
                m_converted_.emplace(
                  make_tensor(extents, elements.begin(), elements.end()));
            } else if constexpr(!std::is_same_v<t_type, float_type>) {
                throw std::runtime_error(
                  "Tensors must hold doubles or the type they are converted "
                  "to");
            }
        };
        buffer::visit_contiguous_buffer(t_kernel, buffer);
    };
    buffer::visit_contiguous_buffer(like_kernel,
                                    buffer::make_contiguous(like.buffer()));
}

} // namespace tensorwrapper::utilities
