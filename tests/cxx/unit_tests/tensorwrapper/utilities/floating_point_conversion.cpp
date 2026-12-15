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

#include <tensorwrapper/utilities/floating_point_conversion.hpp>
#include <tensorwrapper/utilities/make_tensor.hpp>
#include <testing/testing.hpp>
#include <vector>

using namespace tensorwrapper;
using namespace tensorwrapper::utilities;

namespace {

/// Makes a 2 by 2 matrix holding 1, 2, 3, 4, converted to @p FloatType
template<typename FloatType>
Tensor make_matrix() {
    std::vector<FloatType> values{FloatType(1.0), FloatType(2.0),
                                  FloatType(3.0), FloatType(4.0)};
    return make_tensor({2, 2}, values.begin(), values.end());
}

/// Are the elements of @p t, which hold @p FloatType, 1, 2, 3, 4?
template<typename FloatType>
bool is_matrix(const Tensor& t) {
    if(t.rank() != 2) return false;
    const auto values = elements<FloatType>(t);
    if(values.size() != 4) return false;
    for(std::size_t i = 0; i < values.size(); ++i) {
        if(double(types::uq_center(values[i])) != double(i + 1)) return false;
    }
    return true;
}

} // namespace

TEMPLATE_LIST_TEST_CASE("holds_type", "", types::floating_point_types) {
    auto t = make_matrix<TestType>();
    REQUIRE(holds_type<TestType>(t));
    REQUIRE(holds_doubles(t) == std::is_same_v<TestType, double>);
    REQUIRE_THROWS_AS(holds_type<TestType>(Tensor{}), std::runtime_error);
}

TEMPLATE_LIST_TEST_CASE("type_guide", "", types::floating_point_types) {
    auto d0 = make_matrix<double>();
    auto d1 = make_matrix<double>();
    auto t  = make_matrix<TestType>();

    SECTION("One tensor") { REQUIRE(&type_guide(t) == &t); }

    SECTION("All doubles is the last one") {
        REQUIRE(&type_guide(d0, d1) == &d1);
    }

    SECTION("The first one which does not hold doubles") {
        if constexpr(std::is_same_v<TestType, double>) {
            REQUIRE(&type_guide(d0, t, d1) == &d1);
        } else {
            REQUIRE(&type_guide(d0, t, d1) == &t);
            REQUIRE(&type_guide(t, d0) == &t);
        }
    }
}

TEMPLATE_LIST_TEST_CASE("AsTypeOf", "", types::floating_point_types) {
    auto d    = make_matrix<double>();
    auto like = make_matrix<TestType>();

    // N.b. with TestType = float this narrows (see the test case below), and
    // with TestType = ThresholdedAffine this needs explicit construction
    SECTION("Converts doubles") {
        AsTypeOf converted(d, like);
        REQUIRE(holds_type<TestType>(converted.get()));
        REQUIRE(is_matrix<TestType>(converted.get()));
        if constexpr(std::is_same_v<TestType, double>) {
            REQUIRE(&converted.get() == &d); // Nothing to convert
        }
    }

    SECTION("Does not copy a tensor which already has the type") {
        auto t = make_matrix<TestType>();
        AsTypeOf converted(t, like);
        REQUIRE(&converted.get() == &t);
    }

    SECTION("Doubles stay doubles") {
        AsTypeOf converted(d, make_matrix<double>());
        REQUIRE(&converted.get() == &d);
    }

    SECTION("Throws if the tensor is neither doubles nor the type") {
        if constexpr(!std::is_same_v<TestType, float>) {
            auto f = make_matrix<float>();
            REQUIRE_THROWS_AS(AsTypeOf(f, like), std::runtime_error);
        }
    }

    SECTION("Throws if a tensor does not have a buffer") {
        REQUIRE_THROWS_AS(AsTypeOf(Tensor{}, like), std::runtime_error);
        REQUIRE_THROWS_AS(AsTypeOf(d, Tensor{}), std::runtime_error);
    }
}

TEST_CASE("AsTypeOf narrows doubles to floats") {
    std::vector<double> values{0.1, 0.2};
    auto d    = make_tensor({2}, values.begin(), values.end());
    auto like = make_matrix<float>();

    AsTypeOf converted(d, like);
    const auto narrowed = elements<float>(converted.get());
    REQUIRE(narrowed.size() == 2);
    REQUIRE(narrowed[0] == static_cast<float>(0.1));
    REQUIRE(narrowed[1] == static_cast<float>(0.2));
    REQUIRE(double(narrowed[0]) != 0.1); // Precision was lost
}

TEMPLATE_LIST_TEST_CASE("elements", "", types::floating_point_types) {
    auto t = make_matrix<TestType>();
    REQUIRE(is_matrix<TestType>(t));
    if constexpr(!std::is_same_v<TestType, float>) {
        REQUIRE_THROWS_AS(elements<float>(t), std::runtime_error);
    }
}
