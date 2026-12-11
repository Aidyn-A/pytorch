# Owner(s): ["module: cuda"]

import os
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext

import torch
from torch.testing._internal.common_cuda import (
    _get_torch_rocm_version,
    TEST_CUDA,
    TEST_MULTIGPU,
)
from torch.testing._internal.common_utils import (
    get_cycles_per_ms,
    instantiate_parametrized_tests,
    NoTest,
    parametrize,
    requires_cuda_python_bindings,
    run_tests,
    subtest,
    TEST_WITH_ROCM,
    TestCase,
)


@contextmanager
def nonprimary_context(device):
    import ctypes

    from cuda.bindings import driver

    from torch.cuda._utils import _check_cuda_bindings, _get_cuda_library

    torch.cuda.init()
    previous = _check_cuda_bindings(driver.cuCtxGetCurrent())
    context = ctypes.c_void_p()
    error = _get_cuda_library().cuCtxCreate_v2(ctypes.byref(context), 0, device)
    if error:
        raise RuntimeError(f"cuCtxCreate failed: {error}")
    try:
        yield context.value
    finally:
        _check_cuda_bindings(driver.cuCtxDestroy(context.value))
        _check_cuda_bindings(driver.cuCtxSetCurrent(previous))


# NOTE: this needs to be run in a brand new process

if not TEST_CUDA:
    print("CUDA not available, skipping tests", file=sys.stderr)
    TestCase = NoTest


@torch.testing._internal.common_utils.markDynamoStrictTest
class TestCudaPrimaryCtx(TestCase):
    CTX_ALREADY_CREATED_ERR_MSG = (
        "Tests defined in test_cuda_primary_ctx.py must be run in a process "
        "where CUDA contexts are never created. Use either run_test.py or add "
        "--subprocess to run each test in a different subprocess."
    )

    def setUp(self):
        super().setUp()
        for device in range(torch.cuda.device_count()):
            # Ensure context has not been created beforehand
            self.assertFalse(
                torch._C._cuda_hasPrimaryContext(device),
                TestCudaPrimaryCtx.CTX_ALREADY_CREATED_ERR_MSG,
            )

    def test_set_device_0(self):
        # In CUDA 12 the behavior of cudaSetDevice has changed. It eagerly creates context on target.
        # The behavior of `torch.cuda.set_device(0)` should also create context on the device 0.
        # Initially, we should not have any context on device 0.
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        torch.cuda.set_device(0)
        if TEST_WITH_ROCM and _get_torch_rocm_version() < (7, 14):
            # hipSetDevice was lazy through ROCm 7.2: the primary context
            # appears on first real use, not on set_device. Probed lazy on 7.2
            # and eager on 7.14; if a version in between proves eager, lower
            # this threshold.
            self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
            torch.empty(1, device="cuda:0")
            self.assertTrue(torch._C._cuda_hasPrimaryContext(0))
        else:
            # Now after the device was set, the context should present in
            # CUDA 12, and in ROCm 7.14+ which matches the eager behavior.
            self.assertTrue(torch._C._cuda_hasPrimaryContext(0))

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    @parametrize("legacy", [False, True])
    @parametrize("fail", [False, True])
    def test_stream_context_does_not_initialize_previous_device(self, legacy, fail):
        stream = (
            torch.cuda.Stream(device=1) if legacy else torch.Stream(device="cuda:1")
        )
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

        def use_stream():
            previous = torch.cuda.current_stream(1)
            for _ in range(2):
                self.assertEqual(torch.cuda.current_device(), 0)
                scope = torch.cuda.stream(stream) if legacy else stream
                check = (
                    self.assertRaisesRegex(RuntimeError, "stream scope failed")
                    if fail
                    else nullcontext()
                )
                with check, scope:
                    self.assertEqual(torch.cuda.current_device(), 1)
                    with torch.cuda.stream(previous):
                        self.assertEqual(torch.cuda.current_stream(), previous)
                    active = torch.cuda.current_stream()
                    self.assertEqual(active.stream_id, stream.stream_id)
                    if fail:
                        raise RuntimeError("stream scope failed")
                self.assertEqual(torch.cuda.current_device(), 0)
                self.assertEqual(torch.cuda.current_stream(0).stream_id, 0)
                self.assertEqual(torch.cuda.current_stream(1), previous)
                self.assertEqual(torch.cuda._primary_context_devices(), [1])

        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(use_stream).result()

        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

    @unittest.skipIf(TEST_WITH_ROCM, "requires CUDA")
    @parametrize("warm", [False, True])
    @parametrize(
        "operation",
        [
            "current_stream",
            "default_stream",
            "external",
            "capture",
            "query",
            "priority",
        ],
    )
    def test_stream_observation_preserves_contexts(self, warm, operation):
        if warm:
            if not TEST_MULTIGPU:
                self.skipTest("requires two CUDA GPUs")
            torch.empty(1, device="cuda:1")
        if operation in ("current_stream", "default_stream"):
            self.assertEqual(getattr(torch.cuda, operation)(0).device.index, 0)
        elif operation == "external":
            self.assertEqual(torch.cuda.ExternalStream(0, device=0).cuda_stream, 0)
        elif operation == "capture":
            self.assertFalse(torch.cuda.is_current_stream_capturing())
            self.assertFalse(torch.accelerator.current_stream(0).is_capturing())
        else:
            stream = torch.cuda.default_stream(0)
            self.assertEqual(
                stream.query() if operation == "query" else stream.priority,
                True if operation == "query" else 0,
            )
        self.assertEqual(torch.cuda._primary_context_devices(), [1] if warm else [])
        self.assertEqual(torch.cuda.current_device(), 0)

    @unittest.skipIf(TEST_WITH_ROCM or not TEST_MULTIGPU, "requires two CUDA GPUs")
    @parametrize("warm", [False, True])
    def test_external_per_thread_capture_query(self, warm):
        if warm:
            torch.empty(1, device="cuda:1")
        stream = torch.cuda.ExternalStream(2, device=1)
        with ThreadPoolExecutor(max_workers=1) as executor:
            self.assertFalse(executor.submit(stream.is_capturing).result(timeout=30))
            self.assertEqual(executor.submit(torch.cuda.current_device).result(), 0)
        self.assertEqual(torch.cuda._primary_context_devices(), [1] if warm else [])

    @unittest.skipIf(TEST_WITH_ROCM or not TEST_MULTIGPU, "requires two CUDA GPUs")
    def test_stream_priority_range_on_fresh_thread(self):
        torch.empty(1, device="cuda:1")
        with ThreadPoolExecutor(max_workers=1) as executor:
            least, greatest = executor.submit(torch.cuda.Stream.priority_range).result()
        self.assertLessEqual(greatest, least)
        self.assertEqual(torch.cuda._primary_context_devices(), [1])

    @unittest.skipIf(TEST_WITH_ROCM or not TEST_MULTIGPU, "requires two CUDA GPUs")
    @parametrize("getter", ["current_stream", "default_stream"])
    @parametrize("device", [None, -1, torch.device("cuda")])
    def test_deferred_stream_metadata(self, getter, device):
        torch.empty(1, device="cuda:1")
        stream = getattr(torch.cuda, getter)(device)
        self.assertEqual(stream.device, torch.device("cuda:0"))
        self.assertEqual(torch.cuda._primary_context_devices(), [1])

    @unittest.skipIf(TEST_WITH_ROCM or not TEST_MULTIGPU, "requires two CUDA GPUs")
    @parametrize("device", ["cuda", "cuda:0"])
    def test_get_default_device_preserves_contexts(self, device):
        torch.empty(1, device="cuda:1")
        with torch.device(device):
            self.assertEqual(torch.get_default_device(), torch.device("cuda:0"))
        self.assertEqual(torch.cuda._primary_context_devices(), [1])

    @unittest.skipIf(TEST_WITH_ROCM, "requires CUDA")
    def test_copy_preserves_unused_contexts(self):
        if torch.cuda.device_count() < 3:
            self.skipTest("requires three CUDA GPUs")
        src = torch.empty(4, device="cuda:1")
        dst = torch.empty(4, device="cuda:2")
        dst.copy_(src)
        self.assertEqual(torch.cuda._primary_context_devices(), [1, 2])
        self.assertEqual(torch.cuda.current_device(), 0)

    @unittest.skipIf(TEST_WITH_ROCM or not TEST_MULTIGPU, "requires two CUDA GPUs")
    @requires_cuda_python_bindings
    def test_uncached_allocation_honors_deferred_device(self):
        from cuda.bindings import runtime

        from torch.cuda._utils import _check_cuda_bindings

        if torch.cuda.get_allocator_backend() != "native":
            self.skipTest("requires native allocator")
        torch.cuda.init()
        torch.cuda._maybe_exchange_device(1)
        with torch.cuda.caching_allocator_disabled():
            tensor = torch.empty(4, device="cuda")
        self.assertEqual(torch.cuda._primary_context_devices(), [1])
        attrs = _check_cuda_bindings(
            runtime.cudaPointerGetAttributes(tensor.data_ptr())
        )
        self.assertEqual(attrs.device, 1)
        self.assertEqual(tensor.device, torch.device("cuda:1"))

    @unittest.skipIf(TEST_WITH_ROCM or not TEST_MULTIGPU, "requires two CUDA GPUs")
    @parametrize("legacy", [False, True])
    def test_profiler_range_spanning_devices(self, legacy):
        from torch.autograd import profiler_legacy

        torch.empty(1, device="cuda:1")

        def profile_range():
            profiler = (
                profiler_legacy.profile(use_cuda=True)
                if legacy
                else torch.autograd.profiler.profile(
                    use_device="cuda", use_kineto=False
                )
            )
            with profiler:
                with torch.autograd.profiler.record_function("cross_device_range"):
                    torch.empty(1, device="cuda:0")
            events = [
                event
                for event in profiler.function_events
                if event.name == "cross_device_range"
            ]
            self.assertEqual(len(events), 1)
            self.assertGreater(events[0].cpu_time_total, 0)
            self.assertFalse(events[0].kernels)

        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(profile_range).result(timeout=30)

    @unittest.skipIf(TEST_WITH_ROCM or not TEST_MULTIGPU, "requires two CUDA GPUs")
    @requires_cuda_python_bindings
    @parametrize("clear_context", [False, True])
    def test_external_capture_query_without_primary_context(self, clear_context):
        from cuda.bindings import driver

        from torch.cuda._utils import _check_cuda_bindings

        with nonprimary_context(1) as context:
            flags = driver.CUstream_flags.CU_STREAM_NON_BLOCKING
            stream = _check_cuda_bindings(driver.cuStreamCreate(flags))
            try:
                self._check_external_capture(stream, context, clear_context)
            finally:
                _check_cuda_bindings(driver.cuStreamDestroy(stream))

    def _check_external_capture(self, stream, context, clear_context):
        from cuda.bindings import driver

        from torch.cuda._utils import _check_cuda_bindings

        observed = torch.cuda.ExternalStream(int(stream), device=1)
        mode = driver.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_RELAXED
        _check_cuda_bindings(driver.cuStreamBeginCapture(stream, mode))
        try:
            if clear_context:
                _check_cuda_bindings(driver.cuCtxSetCurrent(0))
                contexts = []
            else:
                torch.cuda.set_device(0)
                contexts = [0]
            current = _check_cuda_bindings(driver.cuCtxGetCurrent())
            device = torch.cuda.current_device()
            self.assertTrue(observed.is_capturing())
            self.assertEqual(_check_cuda_bindings(driver.cuCtxGetCurrent()), current)
            self.assertEqual(torch.cuda.current_device(), device)
            self.assertEqual(torch.cuda._primary_context_devices(), contexts)
        finally:
            _check_cuda_bindings(driver.cuCtxSetCurrent(context))
            graph = _check_cuda_bindings(driver.cuStreamEndCapture(stream))
            _check_cuda_bindings(driver.cuGraphDestroy(graph))
        _check_cuda_bindings(driver.cuCtxSetCurrent(current))
        self.assertFalse(observed.is_capturing())
        self.assertEqual(_check_cuda_bindings(driver.cuCtxGetCurrent()), current)
        self.assertEqual(torch.cuda._primary_context_devices(), contexts)

    @unittest.skipIf(TEST_WITH_ROCM or not TEST_MULTIGPU, "requires two CUDA GPUs")
    @parametrize("capture", [False, True])
    def test_graph_does_not_initialize_previous_device(self, capture):
        tensor = torch.empty(4, device="cuda:1")
        if capture:
            with torch.cuda.device(1):
                graph = torch.cuda.CUDAGraph()
                stream = torch.cuda.Stream()
                tensor.zero_()
            with torch.cuda.graph(graph, stream=stream):
                tensor.zero_()
                self.assertTrue(torch.cuda.is_current_stream_capturing())
                self.assertTrue(torch.accelerator.current_stream().is_capturing())
                self.assertEqual(torch.cuda._primary_context_devices(), [1])
            graph.replay()
        else:
            graph = torch.cuda.CUDAGraph()
            with self.assertRaisesRegex(RuntimeError, "non-default stream"):
                graph.capture_begin()
        del graph
        self.assertEqual(torch.cuda.current_device(), 0)
        self.assertEqual(torch.cuda._primary_context_devices(), [1])

    @unittest.skipIf(TEST_WITH_ROCM or not TEST_MULTIGPU, "requires two CUDA GPUs")
    def test_host_registration_on_fresh_threads(self):
        from torch.cuda._pin_memory_utils import pin_memory, unpin_memory

        torch.empty(1, device="cuda:1")
        host = torch.empty(4096, dtype=torch.uint8)
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(pin_memory, host.data_ptr(), host.numel()).result()
            try:
                worker_device = executor.submit(torch.cuda.current_device).result()
                self.assertEqual(worker_device, 0)
                self.assertTrue(host.is_pinned())
                self.assertEqual(torch.cuda._primary_context_devices(), [1])
            finally:
                with ThreadPoolExecutor(max_workers=1) as cleanup:
                    cleanup.submit(unpin_memory, host.data_ptr()).result()
                    worker_device = cleanup.submit(torch.cuda.current_device).result()
                    self.assertEqual(worker_device, 0)
        self.assertFalse(host.is_pinned())
        self.assertEqual(torch.cuda._primary_context_devices(), [1])

    @unittest.skipIf(TEST_WITH_ROCM or not TEST_MULTIGPU, "requires two CUDA GPUs")
    @parametrize("boundary", ["nvtx", "benchmark", "legacy"])
    def test_timing_does_not_initialize_previous_device(self, boundary):
        torch.empty(1, device="cuda:1")
        if boundary == "benchmark":
            from torch.utils.benchmark import Timer

            Timer(stmt="pass").timeit(1)
        else:
            from torch.autograd import profiler_legacy

            scope = (
                profiler_legacy.profile(use_cuda=True)
                if boundary == "legacy"
                else torch.autograd.profiler.emit_nvtx()
            )
            with scope:
                torch.ones(8)
        self.assertEqual(torch.cuda.current_device(), 0)
        self.assertEqual(torch.cuda._primary_context_devices(), [1])

    @unittest.skipIf(TEST_WITH_ROCM or not TEST_MULTIGPU, "requires two CUDA GPUs")
    @parametrize(
        "external", [False, subtest(True, decorators=[requires_cuda_python_bindings])]
    )
    def test_fallback_profiler_on_fresh_thread(self, external):
        with nonprimary_context(1) if external else nullcontext():
            if not external:
                torch.empty(1, device="cuda:1")
            profiler = torch.autograd.profiler.profile(
                use_device="cuda", use_kineto=False
            )
            with profiler:
                torch.ones(8)
            holder = [profiler]
            del profiler

            def process_events():
                self.assertEqual(torch.cuda.current_device(), 0)
                events = holder.pop().function_events
                self.assertEqual(torch.cuda.current_device(), 0)
                return events

            with ThreadPoolExecutor(max_workers=1) as executor:
                events = executor.submit(process_events).result(timeout=30)
            self.assertTrue(any(event.device_time_total > 0 for event in events))
            self.assertEqual(
                torch.cuda._primary_context_devices(), [] if external else [1]
            )

    @unittest.skipIf(TEST_WITH_ROCM, "requires CUDA")
    def test_synchronize_without_context(self):
        torch._C._cuda_synchronizeAllDevices()
        self.assertEqual(torch.cuda._primary_context_devices(), [])

    @unittest.skipIf(TEST_WITH_ROCM or not TEST_MULTIGPU, "requires two CUDA GPUs")
    @parametrize("warm_current_device", [False, True])
    def test_synchronize_active_devices(self, warm_current_device):
        if os.environ.get("CUDA_LAUNCH_BLOCKING") == "1":
            self.skipTest("requires asynchronous CUDA launches")
        current = torch.empty(1, device="cuda:0") if warm_current_device else None
        with torch.cuda.device(1):
            cycles = int(100 * get_cycles_per_ms())
            event = torch.cuda.Event()
            torch.cuda._sleep(cycles)
            event.record()
        self.assertFalse(event.query())
        torch._C._cuda_synchronizeAllDevices()
        self.assertTrue(event.query())
        self.assertEqual(torch.cuda.current_device(), 0)
        self.assertEqual(
            torch.cuda._primary_context_devices(),
            [0, 1] if warm_current_device else [1],
        )
        if current is not None:
            self.assertEqual(current.device.index, 0)

    @unittest.skipIf(TEST_WITH_ROCM, "requires CUDA")
    @parametrize("backend", ["native", "cudaMallocAsync"])
    def test_cold_allocator_bookkeeping(self, backend):
        if torch.cuda.get_allocator_backend() != backend:
            env = os.environ.copy()
            env["PYTORCH_ALLOC_CONF"] = f"backend:{backend}"
            env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            name = f"{type(self).__name__}.{self._testMethodName}"
            proc = subprocess.run(
                [sys.executable, __file__, name],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            return
        device = 1 if TEST_MULTIGPU else 0
        self.assertEqual(torch.cuda.get_per_process_memory_fraction(device), 1.0)
        self.assertEqual(torch.cuda._primary_context_devices(), [])
        torch.cuda.reset_peak_memory_stats(device)
        self.assertEqual(torch.cuda._primary_context_devices(), [])
        limit = 4 * 1024 * 1024
        fraction = limit / torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(fraction, device)
        reported = torch.cuda.get_per_process_memory_fraction(device)
        self.assertAlmostEqual(reported, fraction)
        self.assertEqual(torch.cuda._primary_context_devices(), [])
        target = torch.device("cuda", device)
        tensor = torch.empty(1, device=target)
        reported = torch.cuda.get_per_process_memory_fraction(device)
        self.assertAlmostEqual(reported, fraction)
        with self.assertRaises(torch.OutOfMemoryError):
            torch.empty(2 * limit, dtype=torch.uint8, device=target)
        self.assertEqual(torch.cuda._primary_context_devices(), [device])
        self.assertEqual(tensor.device, target)

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    @parametrize("use_device_context", [False, True])
    def test_compile_does_not_initialize_previous_device(self, use_device_context):
        def fn(x):
            scope = torch.cuda.device(1) if use_device_context else nullcontext()
            with scope:
                return x.view_as(x)

        x = torch.empty(4, device="cuda:1")
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertEqual(torch.cuda.current_device(), 0)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        for _ in range(2):
            result = compiled(x)
            self.assertEqual(result.device, x.device)
            self.assertEqual(torch.cuda.current_device(), 0)
            self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    @parametrize("defer_first", [False, True])
    @parametrize("fail_trace", [False, True])
    def test_compile_device_exchange_cleanup(self, defer_first, fail_trace):
        def fn(x):
            if defer_first:
                torch.cuda._maybe_exchange_device(0)
                torch.cuda._exchange_device(1)
            else:
                previous = torch.cuda._exchange_device(1)
                torch.cuda._maybe_exchange_device(previous)
            if fail_trace:
                raise RuntimeError("device exchange tracing failed")
            return x.view_as(x)

        x = torch.empty(4, device="cuda:1")
        scope = torch.cuda.device(1) if defer_first else nullcontext()
        with scope:
            previous = torch.cuda.current_device()
            self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
            compiled = torch.compile(fn, backend="eager", fullgraph=True)
            if fail_trace:
                with self.assertRaisesRegex(
                    torch._dynamo.exc.Unsupported, "Observed exception"
                ):
                    compiled(x)
            else:
                for _ in range(2):
                    result = compiled(x)
                    self.assertEqual(result.device, x.device)
                    self.assertEqual(torch.cuda.current_device(), previous)
            self.assertEqual(torch.cuda.current_device(), previous)
            self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertEqual(torch.cuda.current_device(), 0)
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    def test_str_repr(self):
        x = torch.randn(1, device="cuda:1")

        # We should have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

        str(x)
        repr(x)

        # We should still have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    def test_copy(self):
        x = torch.randn(1, device="cuda:1")

        # We should have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

        y = torch.randn(1, device="cpu")
        y.copy_(x)

        # We should still have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    def test_pin_memory(self):
        x = torch.randn(1, device="cuda:1")

        # We should have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

        self.assertFalse(x.is_pinned())

        # We should still have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

        x = torch.randn(3, device="cpu").pin_memory()

        # We should still have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

        self.assertTrue(x.is_pinned())

        # We should still have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

        x = torch.randn(3, device="cpu", pin_memory=True)

        # We should still have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

        x = torch.zeros(3, device="cpu", pin_memory=True)

        # We should still have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

        x = torch.empty(3, device="cpu", pin_memory=True)

        # We should still have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

        x = x.pin_memory()

        # We should still have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    def test_event_destroy(self):
        event = torch.Event(device="cuda:1")
        # Init CUDA streams with cuda:1 as the current device, otherwise the
        # stream priority query initializes a context on cuda:0.
        with torch.cuda.device(1):
            stream = torch.cuda.current_stream()
            event.record(stream)

        # We should have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

        # Destroying the event must restore the lazily-set current device
        # without initializing its context.
        del event

        # We should still have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))


instantiate_parametrized_tests(TestCudaPrimaryCtx)


if __name__ == "__main__":
    run_tests()
