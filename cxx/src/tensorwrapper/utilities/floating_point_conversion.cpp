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
#include <tuple>
#include <vector>
#include <wtf/buffer/buffer_view.hpp>
#include <wtf/cast/policies.hpp>

namespace tensorwrapper::utilities {

AsTypeOf::AsTypeOf(const_tensor_reference t, const_tensor_reference like) :
  m_pt_(&t) {
    auto kernel = [&](auto like_values) {
        using float_type =
          std::remove_cv_t<typename decltype(like_values)::value_type>;

        if(holds_type<float_type>(t)) return; // Nothing to convert

        if(!holds_doubles(t))
            throw std::runtime_error(
              "Tensors must hold doubles or the type they are converted to");

        // Constructible, not Convertible, since some types (e.g.,
        // ThresholdedAffine) can only be explicitly constructed from a double
        using policy       = wtf::cast::policies::Constructible;
        using from_types   = std::tuple<double>;
        const auto& buffer = buffer::make_contiguous(t.buffer());
        auto elements = wtf::buffer::convert_to<float_type, policy, from_types>(
          buffer.get_immutable_data());

        const auto& shape = buffer.shape();
        std::vector<std::size_t> extents;
        for(std::size_t i = 0; i < shape.rank(); ++i)
            extents.push_back(shape.extent(i));
        m_converted_.emplace(
          make_tensor(extents, elements.begin(), elements.end()));
    };
    buffer::visit_contiguous_buffer(kernel,
                                    buffer::make_contiguous(like.buffer()));
}

} // namespace tensorwrapper::utilities
