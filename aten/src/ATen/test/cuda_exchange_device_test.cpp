#include <gtest/gtest.h>

#include <ATen/DeviceAccelerator.h>
#include <ATen/cuda/CUDAContext.h>


TEST(CudaExchangeDeviceTest, checkPrimaryContext) {
  if (!at::cuda::is_available()) {
    return;
  }

  ASSERT_FALSE(at::cuda::hasPrimaryContext(0));
  at::cuda::MaybeExchangeDevice(0);
  ASSERT_FALSE(at::cuda::hasPrimaryContext(0));
  at::accelerator::maybeExchangeDevice(0);
  ASSERT_FALSE(at::cuda::hasPrimaryContext(0));

  if (at::cuda::device_count() > 1) {
    ASSERT_FALSE(at::cuda::hasPrimaryContext(1));
    auto stream = at::cuda::getStreamFromPool(false, 1);
    auto high_priority_stream = at::cuda::getStreamFromPool(true, 1);
    ASSERT_EQ(stream.device_index(), 1);
    ASSERT_LE(high_priority_stream.priority(), stream.priority());
    ASSERT_FALSE(at::cuda::hasPrimaryContext(0));
    at::cuda::ExchangeDevice(1);
    ASSERT_TRUE(at::cuda::hasPrimaryContext(1));
    ASSERT_EQ(at::cuda::MaybeExchangeDevice(0), 1);
    ASSERT_EQ(at::cuda::current_device(), 0);
    ASSERT_EQ(at::cuda::MaybeExchangeDevice(1), 1);
    ASSERT_EQ(at::cuda::current_device(), 1);
    ASSERT_FALSE(at::cuda::hasPrimaryContext(0));
    if (at::cuda::device_count() > 2) {
      at::cuda::ExchangeDevice(2);
      ASSERT_EQ(at::cuda::MaybeExchangeDevice(0), 2);
      ASSERT_EQ(at::cuda::MaybeExchangeDevice(1), 2);
      ASSERT_EQ(at::cuda::current_device(), 1);
      ASSERT_FALSE(at::cuda::hasPrimaryContext(0));
    }
  }

  ASSERT_FALSE(at::cuda::hasPrimaryContext(0));
  at::cuda::MaybeExchangeDevice(0);
  ASSERT_FALSE(at::cuda::hasPrimaryContext(0));
  at::accelerator::maybeExchangeDevice(0);
  ASSERT_FALSE(at::cuda::hasPrimaryContext(0));
  at::accelerator::exchangeDevice(0);
  ASSERT_TRUE(at::cuda::hasPrimaryContext(0));
}
