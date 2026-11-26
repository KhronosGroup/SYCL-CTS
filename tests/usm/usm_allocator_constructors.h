/*******************************************************************************
//
//  SPDX-FileCopyrightText: 2021 The Khronos Group Inc.
//  SPDX-License-Identifier: Apache-2.0
//
//  SYCL 2020 Conformance Test Suite
//
//  Common checks for sycl::usm_allocator constructors
//
*******************************************************************************/

#ifndef __SYCLCTS_TESTS_USM_ALLOCATOR_CONSTRUCTORS_H
#define __SYCLCTS_TESTS_USM_ALLOCATOR_CONSTRUCTORS_H

#include "../../util/usm_helper.h"
#include "../common/common.h"
#include "usm_allocations_helper.h"
#include <memory>
#include <type_traits>

namespace usm_allocator_constructors {
using namespace sycl_cts;

/** @brief Check that two allocators compare equal, using both operator== and
 *         operator!=, in both directions
 */
template <typename AllocA, typename AllocB>
static void check_equal(util::logger& log, const AllocA& a, const AllocB& b,
                        const std::string& hint) {
  if (!(a == b) || !(b == a)) {
    FAIL(log, "usm_allocator equality operator does not work correctly (" +
                  hint + ")");
  }
  if ((a != b) || (b != a)) {
    FAIL(log, "usm_allocator non-equality operator does not work correctly (" +
                  hint + ")");
  }
}

/** @brief Check that two allocators compare unequal, using both operator==
 *         and operator!=, in both directions
 */
template <typename AllocA, typename AllocB>
static void check_not_equal(util::logger& log, const AllocA& a, const AllocB& b,
                            const std::string& hint) {
  if ((a == b) || (b == a)) {
    FAIL(log, "usm_allocator equality operator does not work correctly (" +
                  hint + ")");
  }
  if (!(a != b) || !(b != a)) {
    FAIL(log, "usm_allocator non-equality operator does not work correctly (" +
                  hint + ")");
  }
}

/** @brief Run tests for given usm::alloc
 */
template <typename T, sycl::usm::alloc kind>
static void run_ctors_test_for_kind(util::logger& log) {
  using namespace usm_alloc_help;
  auto queue = util::get_cts_object::queue();

  if (!usm_alloc_help::allocation_supported<kind>(log, queue)) {
    log.note(" (test skipped) for kind: " +
             std::string(usm_helper::get_allocation_description<kind>()));
    return;
  }
  auto ctx = queue.get_context();
  auto dev = queue.get_device();
  sycl::property_list pl{};
  constexpr std::size_t count = 10;
  /** Possible universal values for alignment are powers of two (8, 16, etc)
   *  Behaviour is backend-specific if incorrect alignment passed
   */
  constexpr std::size_t align = 8;

  using AllocatorT = sycl::usm_allocator<T, kind, align>;
  // Custom deleter
  using DeleterT = usm_custom_deleter<T, AllocatorT, count>;
  using PtrType = std::unique_ptr<T, DeleterT>;

  /** Check (context, device) constructor
   */
  {
    AllocatorT allctr(ctx, dev);
    PtrType ptr(allctr.allocate(count), DeleterT{allctr});
    if (!check_ptr_kind(ptr, ctx, kind)) {
      FAIL(log,
           "Constructor (context, device) for kind: " +
               std::string(usm_helper::get_allocation_description<kind>()));
    }
  }

  // Check (context, device, property_list) constructor
  {
    AllocatorT allctr(ctx, dev, pl);
    PtrType ptr(allctr.allocate(count), DeleterT{allctr});
    if (!check_ptr_kind(ptr, ctx, kind)) {
      FAIL(log,
           "Constructor (context, device)" +
               std::string(usm_helper::get_allocation_description<kind>()));
    }
  }

  /** Check (queue) constructor
   */
  {
    AllocatorT allctr(queue);
    PtrType ptr(allctr.allocate(count), DeleterT{allctr});
    if (!check_ptr_kind(ptr, ctx, kind)) {
      FAIL(log,
           "Constructor (queue) for kind: " +
               std::string(usm_helper::get_allocation_description<kind>()));
    }
  }

  // Check (queue, property_list) constructor
  {
    AllocatorT allctr(queue, pl);
    PtrType ptr(allctr.allocate(count), DeleterT{allctr});
    if (!check_ptr_kind(ptr, ctx, kind)) {
      FAIL(log,
           "Constructor (context, device)" +
               std::string(usm_helper::get_allocation_description<kind>()));
    }
  }

  /** Check copy constructor
   */
  {
    AllocatorT other(ctx, dev);
    PtrType ptr_other(other.allocate(count), DeleterT{other});

    AllocatorT allctr(other);
    PtrType ptr(allctr.allocate(count), DeleterT{allctr});

    if (!compare_ptrs_kind(ptr, ptr_other, ctx)) {
      FAIL(log,
           "Copy constructor for kind: " +
               std::string(usm_helper::get_allocation_description<kind>()));
    }
  }

  /** Check move constructor
   */
  {
    AllocatorT other(ctx, dev);
    T* other_ptr = other.allocate(count);

    AllocatorT allctr(std::move(other));
    // Both pointers should be deleted by 'allctr' because 'other' was moved
    PtrType ptr_other(other_ptr, DeleterT{allctr});
    PtrType ptr(allctr.allocate(count), DeleterT{allctr});

    if (!compare_ptrs_kind(ptr, ptr_other, ctx)) {
      FAIL(log,
           "Move constructor for kind: " +
               std::string(usm_helper::get_allocation_description<kind>()));
    }
  }

  /** Check copy constructor for allocator with different T type
   */
  {
    using U = custom_type;
    using AllocDiffTType = sycl::usm_allocator<U, kind, align>;
    using DeleterDiffTType = usm_custom_deleter<U, AllocDiffTType, count>;
    using OtherPtrType = std::unique_ptr<U, DeleterDiffTType>;

    AllocDiffTType other(ctx, dev);
    OtherPtrType ptr_other(other.allocate(count), DeleterDiffTType{other});

    AllocatorT allctr(other);
    PtrType ptr(allctr.allocate(count), DeleterT{allctr});

    if (!compare_ptrs_kind(ptr, ptr_other, ctx)) {
      FAIL(log,
           "Copy constructor (usm_allocator<U,...>) for kind: " +
               std::string(usm_helper::get_allocation_description<kind>()));
    }
  }

  /** Check move assignment
   */
  {
    AllocatorT other(queue);
    T* other_ptr = other.allocate(count);

    AllocatorT allctr(ctx, dev);
    allctr = std::move(other);
    // Both pointers should be deleted by 'allctr' because 'other' was moved
    PtrType ptr_other(other_ptr, DeleterT{allctr});
    PtrType ptr(allctr.allocate(count), DeleterT{allctr});

    if (!compare_ptrs_kind(ptr, ptr_other, ctx)) {
      FAIL(log,
           "Move assignment for kind: " +
               std::string(usm_helper::get_allocation_description<kind>()));
    }
  }

  /** Check equality operator
   *
   *  Allocators compare equal if and only if they have the same USM kind,
   *  context and device. The value type and alignment do not affect equality.
   */
  {
    const std::string kind_hint =
        " for kind: " +
        std::string(usm_helper::get_allocation_description<kind>());

    AllocatorT allctrA(ctx, dev);

    // Copy constructed
    AllocatorT allctrB(allctrA);
    check_equal(log, allctrA, allctrB, "copy constructed" + kind_hint);

    // Copy assigned
    AllocatorT allctrC(queue);
    allctrC = allctrA;
    check_equal(log, allctrA, allctrC, "copy assigned" + kind_hint);

    // Constructed separately from the same context and device
    AllocatorT allctrD(ctx, dev);
    check_equal(log, allctrA, allctrD,
                "constructed from the same context and device" + kind_hint);

    // Different USM kind
    using AllocatorDiffKindT =
        sycl::usm_allocator<T, other_kind<kind>(), align>;
    if (usm_alloc_help::allocation_supported<other_kind<kind>()>(log, queue)) {
      AllocatorDiffKindT allctrDiffKind(ctx, dev);
      check_not_equal(log, allctrA, allctrDiffKind,
                      "different USM kind" + kind_hint);
    } else {
      log.note("(skipped inequality check with different USM kind)" +
               kind_hint);
    }

    // Different alignment
    using AllocatorDiffAlignT = sycl::usm_allocator<T, kind, align * 2>;
    AllocatorDiffAlignT allctrDiffAlign(ctx, dev);
    check_equal(log, allctrA, allctrDiffAlign,
                "different alignment" + kind_hint);

    // Different value type
    using AllocatorDiffTypeT = sycl::usm_allocator<custom_type, kind, align>;
    AllocatorDiffTypeT allctrDiffType(ctx, dev);
    check_equal(log, allctrA, allctrDiffType,
                "different value type" + kind_hint);

    // Different context
    sycl::context other_ctx(dev);
    AllocatorT allctrDiffCtx(other_ctx, dev);
    check_not_equal(log, allctrA, allctrDiffCtx,
                    "different context" + kind_hint);
  }

  /** Check noexcept guarantees
   */
  {
    using AllocDiffTType = sycl::usm_allocator<custom_type, kind, align>;
    const std::string kind_hint =
        " for kind: " +
        std::string(usm_helper::get_allocation_description<kind>());

    if (!std::is_nothrow_move_constructible_v<AllocatorT>) {
      FAIL(log, "usm_allocator move constructor is not noexcept" + kind_hint);
    }
    if (!std::is_nothrow_move_assignable_v<AllocatorT>) {
      FAIL(log, "usm_allocator move assignment operator is not noexcept" +
                    kind_hint);
    }
    if (!std::is_nothrow_constructible_v<AllocatorT, const AllocDiffTType&>) {
      FAIL(log, "usm_allocator rebinding copy constructor is not noexcept" +
                    kind_hint);
    }
  }

// TODO: Remove the ProtoSYCL guard once usm_allocator provides has_property
// and get_property: https://github.com/0x12CC/ProtoSYCL/issues/7
#if !SYCL_CTS_COMPILING_WITH_PROTOSYCL
  /** Check property interface when constructed without properties
   */
  {
    using PropT = sycl::property::buffer::use_host_ptr;
    const std::string kind_hint =
        " for kind: " +
        std::string(usm_helper::get_allocation_description<kind>());
    AllocatorT allctr(ctx, dev, pl);

    if (!noexcept(allctr.template has_property<PropT>())) {
      FAIL(log, "usm_allocator::has_property is not noexcept" + kind_hint);
    }

    if (allctr.template has_property<PropT>()) {
      FAIL(log,
           "usm_allocator::has_property returned true for a property it was "
           "not constructed with" +
               kind_hint);
    }

    try {
      (void)allctr.template get_property<PropT>();
      FAIL(log,
           "usm_allocator::get_property did not throw for a property it was "
           "not constructed with" +
               kind_hint);
    } catch (const sycl::exception& e) {
      if (e.code() != sycl::errc::invalid) {
        FAIL(log,
             "usm_allocator::get_property threw an exception with the wrong "
             "error code" +
                 kind_hint);
      }
    }
  }
#endif  // !SYCL_CTS_COMPILING_WITH_PROTOSYCL
}

/** @brief Main test-suite
 *  @tparam T Testing type
 */
template <typename T>
class check_usm_allocator_constructors {
 public:
  void operator()(util::logger& log) {
    run_ctors_test_for_kind<T, sycl::usm::alloc::host>(log);
    run_ctors_test_for_kind<T, sycl::usm::alloc::shared>(log);
  }
};

}  // namespace usm_allocator_constructors

#endif  // __SYCLCTS_TESTS_USM_ALLOCATOR_CONSTRUCTORS_H
