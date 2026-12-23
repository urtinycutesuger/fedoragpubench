#!/usr/bin/env python3
"""페도라용 GPU 벤치마크 (OpenCL, NVIDIA/AMD/Intel 공용)

파이썬 표준 라이브러리만 쓰므로 pip 설치가 필요 없습니다.
OpenCL 드라이버가 없으면 그래픽카드에 맞는 설치 명령을 알려 줍니다.

  python3 gpubench.py                  전체 측정 (약 20초)
  python3 gpubench.py --list           사용할 수 있는 장치 보기
  python3 gpubench.py --device 1       장치를 골라서 측정
  python3 gpubench.py --json out.json  결과를 파일로도 저장
"""

import argparse
import array
import contextlib
import ctypes as C
import datetime
import json
import os
import platform
import random
import statistics
import struct
import sys
import time
import types
import unicodedata
from pathlib import Path

# ── OpenCL 바인딩 ─────────────────────────────────────────────────────────────

i32, u32, u64, f32, size, ptr = (
    C.c_int32, C.c_uint32, C.c_uint64, C.c_float, C.c_size_t, C.c_void_p)

# 이름: (반환형, 인자형). ptr을 돌려주는 함수는 마지막 인자로 오류 코드를 내보낸다.
SIGNATURES = {
    "clGetPlatformIDs": (i32, [u32, ptr, ptr]),
    "clGetPlatformInfo": (i32, [ptr, u32, size, ptr, ptr]),
    "clGetDeviceIDs": (i32, [ptr, u64, u32, ptr, ptr]),
    "clGetDeviceInfo": (i32, [ptr, u32, size, ptr, ptr]),
    "clCreateContext": (ptr, [ptr, u32, ptr, ptr, ptr, ptr]),
    "clCreateCommandQueue": (ptr, [ptr, ptr, u64, ptr]),
    "clCreateBuffer": (ptr, [ptr, u64, size, ptr, ptr]),
    "clCreateProgramWithSource": (ptr, [ptr, u32, ptr, ptr, ptr]),
    "clBuildProgram": (i32, [ptr, u32, ptr, C.c_char_p, ptr, ptr]),
    "clGetProgramBuildInfo": (i32, [ptr, ptr, u32, size, ptr, ptr]),
    "clCreateKernel": (ptr, [ptr, C.c_char_p, ptr]),
    "clGetKernelWorkGroupInfo": (i32, [ptr, ptr, u32, size, ptr, ptr]),
    "clSetKernelArg": (i32, [ptr, u32, size, ptr]),
    "clEnqueueNDRangeKernel": (i32, [ptr, ptr, u32, ptr, ptr, ptr, u32, ptr, ptr]),
    "clEnqueueWriteBuffer": (i32, [ptr, ptr, u32, size, size, ptr, u32, ptr, ptr]),
    "clEnqueueReadBuffer": (i32, [ptr, ptr, u32, size, size, ptr, u32, ptr, ptr]),
    "clEnqueueMapBuffer": (ptr, [ptr, ptr, u32, u64, size, size, u32, ptr, ptr, ptr]),
    "clEnqueueUnmapMemObject": (i32, [ptr, ptr, ptr, u32, ptr, ptr]),
    "clFinish": (i32, [ptr]),
    "clWaitForEvents": (i32, [u32, ptr]),
    "clGetEventProfilingInfo": (i32, [ptr, u32, size, ptr, ptr]),
    "clReleaseEvent": (i32, [ptr]),
    "clReleaseMemObject": (i32, [ptr]),
}

CL_PLATFORM_NAME = 0x0902
CL_DEVICE_TYPE_GPU, CL_DEVICE_TYPE_ALL = 4, 0xFFFFFFFF
CL_DEVICE_TYPE = 0x1000
CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002
CL_DEVICE_MAX_CLOCK_FREQUENCY = 0x100C
CL_DEVICE_MAX_MEM_ALLOC_SIZE = 0x1010
CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F
CL_DEVICE_NAME = 0x102B
CL_DRIVER_VERSION = 0x102D
CL_DEVICE_VERSION = 0x102F
CL_DEVICE_EXTENSIONS = 0x1030
CL_DEVICE_DOUBLE_FP_CONFIG, CL_FP_SOFT_FLOAT = 0x1032, 1 << 6
CL_DEVICE_HOST_UNIFIED_MEMORY = 0x1035
CL_DEVICE_COMPUTE_CAPABILITY_MAJOR_NV = 0x4000
CL_DEVICE_BOARD_NAME_AMD = 0x4038
CL_CONTEXT_PLATFORM = 0x1084
CL_QUEUE_PROFILING_ENABLE = 2
CL_MEM_READ_WRITE, CL_MEM_ALLOC_HOST_PTR = 1, 16
CL_MAP_READ, CL_MAP_WRITE = 1, 2
CL_PROGRAM_BUILD_LOG = 0x1183
CL_KERNEL_WORK_GROUP_SIZE = 0x11B0
CL_PROFILING_COMMAND_START, CL_PROFILING_COMMAND_END = 0x1282, 0x1283
CL_PLATFORM_NOT_FOUND_KHR = -1001

ERRORS = {
    -1: "장치를 찾을 수 없음", -2: "장치를 사용할 수 없음", -3: "컴파일러를 사용할 수 없음",
    -4: "메모리 할당 실패", -5: "장치 자원 부족", -6: "호스트 메모리 부족",
    -7: "시간 측정 정보 없음", -11: "GPU 프로그램 컴파일 실패", -14: "GPU에서 실행이 실패함",
    -36: "명령 큐를 쓸 수 없음", -54: "작업 그룹 크기 오류", -61: "버퍼 크기 오류",
    -1001: "OpenCL 드라이버 없음",
}


class CLError(Exception):
    def __init__(self, func, code, detail=""):
        super().__init__(f"{func}: {ERRORS.get(code, 'OpenCL 오류')} ({code}){detail}")
        self.code = code


class WrongResult(Exception):
    """GPU가 계산한 값이 정답과 다르다. 이런 측정값은 믿을 수 없으므로 버린다."""
    def __init__(self, detail):
        super().__init__(f"GPU가 낸 값이 정답과 다릅니다 ({detail})")


def load_opencl():
    """OpenCL 라이브러리를 열어, 실패하면 CLError를 내는 함수 묶음으로 만든다."""
    # Mesa의 OpenCL(rusticl)은 AMD, Intel GPU와 FP64를 기본으로 꺼 두므로 켜 준다. 이 목록은 기본값을
    # 대체하기 때문에, 원래 켜져 있던 뒤쪽 셋(ARM 기기용)도 함께 적어야 한다.
    os.environ.setdefault("RUSTICL_ENABLE", "radeonsi,iris,asahi,freedreno,panfrost")
    os.environ.setdefault("RUSTICL_FEATURES", "fp64")
    lib = C.CDLL("OpenCL.dll" if os.name == "nt" else "libOpenCL.so.1")

    def checked(name, func, returns_handle):
        def status_call(*args):
            code = func(*args)
            if code:
                raise CLError(name, code)

        def handle_call(*args):
            code = i32()
            handle = func(*args, C.byref(code))
            if code.value:
                raise CLError(name, code.value)
            return ptr(handle)

        return handle_call if returns_handle else status_call

    cl = types.SimpleNamespace()
    for name, (restype, argtypes) in SIGNATURES.items():
        func = getattr(lib, name)
        func.restype, func.argtypes = restype, argtypes
        setattr(cl, name, checked(name, func, restype is ptr))
    return cl


def query(func, *head, text=False):
    """clGet...Info 함수를 크기, 내용 순으로 두 번 불러 정수나 문자열로 돌려준다."""
    n = size()
    func(*head, 0, None, C.byref(n))
    buf = C.create_string_buffer(max(n.value, 1))
    func(*head, n.value, buf, None)
    if text:
        return buf.raw.split(b"\0", 1)[0].decode("utf-8", "replace").strip()
    return int.from_bytes(buf.raw[:n.value], sys.byteorder)


class Device:
    def __init__(self, cl, platform_id, handle):
        self.cl, self.platform_id, self.handle = cl, platform_id, ptr(handle)
        self.platform = query(cl.clGetPlatformInfo, platform_id, CL_PLATFORM_NAME, text=True)
        self.extensions = set(self.get(CL_DEVICE_EXTENSIONS, "", text=True).split())
        self.name = self.get(CL_DEVICE_NAME, "이름 없는 장치", text=True)
        if "cl_amd_device_attribute_query" in self.extensions:
            # AMD 드라이버의 장치 이름은 코드명(gfx1100 등)이라 제품명을 따로 묻는다.
            board = self.get(CL_DEVICE_BOARD_NAME_AMD, "", text=True)
            if board and board not in self.name:
                self.name = f"{board} ({self.name})"
        self.version = self.get(CL_DEVICE_VERSION, "?", text=True)
        self.driver = self.get(CL_DRIVER_VERSION, "?", text=True)
        self.is_gpu = bool(self.get(CL_DEVICE_TYPE, 0) & CL_DEVICE_TYPE_GPU)
        self.units = max(self.get(CL_DEVICE_MAX_COMPUTE_UNITS, 1), 1)
        self.clock_mhz = self.get(CL_DEVICE_MAX_CLOCK_FREQUENCY, 0)
        self.memory = self.get(CL_DEVICE_GLOBAL_MEM_SIZE, 0)
        self.max_alloc = self.get(CL_DEVICE_MAX_MEM_ALLOC_SIZE, 0)
        self.shares_ram = bool(self.get(CL_DEVICE_HOST_UNIFIED_MEMORY, 0))
        if self.get(CL_DEVICE_DOUBLE_FP_CONFIG, 0) & CL_FP_SOFT_FLOAT:
            # 일부 Intel GPU의 FP64는 소프트웨어 흉내라서 하드웨어 성능으로 볼 수 없다.
            self.extensions.discard("cl_khr_fp64")
        if ("cl_nv_device_attribute_query" in self.extensions
                and self.get(CL_DEVICE_COMPUTE_CAPABILITY_MAJOR_NV, 0) >= 6):
            # NVIDIA 드라이버는 파스칼(6) 이후 GPU에서 FP16이 되는데도 목록에는 넣지 않는다.
            self.extensions.add("cl_khr_fp16")

    def get(self, key, default, text=False):
        try:
            return query(self.cl.clGetDeviceInfo, self.handle, key, text=text)
        except CLError:
            return default


def find_devices(cl):
    count = u32()
    cl.clGetPlatformIDs(0, None, C.byref(count))
    platforms = (ptr * count.value)()
    cl.clGetPlatformIDs(count.value, platforms, None)
    devices = []
    for p in platforms:
        try:
            cl.clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, None, C.byref(count))
            handles = (ptr * count.value)()
            cl.clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, count.value, handles, None)
        except CLError:  # 장치가 하나도 없는 플랫폼
            continue
        devices += [Device(cl, p, h) for h in handles]
    return devices


class Session:
    """장치 하나의 컨텍스트와 명령 큐. 커널 실행과 시간 측정을 맡는다."""

    def __init__(self, dev):
        self.cl, self.dev, self.buffers, self.programs = dev.cl, dev, [], {}
        self.devices = (ptr * 1)(dev.handle.value)
        props = (C.c_ssize_t * 3)(CL_CONTEXT_PLATFORM, dev.platform_id, 0)
        self.context = self.cl.clCreateContext(props, 1, self.devices, None, None)
        try:
            self.queue = self.cl.clCreateCommandQueue(
                self.context, dev.handle, CL_QUEUE_PROFILING_ENABLE)
        except CLError:     # GPU 타이머가 없는 드라이버. run()이 실제 경과 시간을 쓴다.
            self.queue = self.cl.clCreateCommandQueue(self.context, dev.handle, 0)

    def build(self, source):
        text = C.c_char_p(source.encode("ascii"))
        program = self.cl.clCreateProgramWithSource(self.context, 1, C.byref(text), None)
        try:
            self.cl.clBuildProgram(program, 1, self.devices, b"-cl-mad-enable", None, None)
        except CLError as e:
            log = query(self.cl.clGetProgramBuildInfo, program, self.dev.handle,
                        CL_PROGRAM_BUILD_LOG, text=True)
            raise CLError("clBuildProgram", e.code, "\n" + log[-2000:]) from None
        return program

    def kernel(self, source, name, *args):
        """소스를 (처음 한 번만) 컴파일하고 인자를 채운 커널을 만든다."""
        if source not in self.programs:
            self.programs[source] = self.build(source)
        kernel = self.cl.clCreateKernel(self.programs[source], name.encode())
        for i, arg in enumerate(args):
            self.set_arg(kernel, i, arg)
        return kernel

    def set_arg(self, kernel, index, arg):
        self.cl.clSetKernelArg(kernel, index, C.sizeof(arg), C.byref(arg))

    def buffer(self, nbytes, flags=CL_MEM_READ_WRITE):
        buf = self.cl.clCreateBuffer(self.context, flags, nbytes, None)
        self.buffers.append(buf)
        return buf

    @contextlib.contextmanager
    def scope(self):
        """이 블록 안에서 만든 버퍼를 블록이 끝날 때 해제한다."""
        mark = len(self.buffers)
        try:
            yield
        finally:
            while len(self.buffers) > mark:
                self.cl.clReleaseMemObject(self.buffers.pop())

    def write(self, buf, data):
        view = (C.c_char * (len(data) * data.itemsize)).from_buffer(data)
        self.cl.clEnqueueWriteBuffer(self.queue, buf, 1, 0, C.sizeof(view), view, 0, None, None)

    def read(self, buf, offset, fmt):
        """버퍼의 offset 바이트 위치에서 struct 형식 fmt만큼 읽는다."""
        out = C.create_string_buffer(struct.calcsize(fmt))
        self.cl.clEnqueueReadBuffer(self.queue, buf, 1, offset, len(out), out, 0, None, None)
        return struct.unpack(fmt, out.raw)

    def run(self, kernel, global_size, count=1):
        """커널을 count번 이어서 실행하고 걸린 시간을 초로 돌려준다."""
        dims = len(global_size)
        limit = query(self.cl.clGetKernelWorkGroupInfo, kernel, self.dev.handle,
                      CL_KERNEL_WORK_GROUP_SIZE)
        side = 8 if dims == 2 else 64       # 작업 그룹은 항상 64개, 2차원이면 8x8
        while side ** dims > max(limit, 1):
            side //= 2
        g, l = (size * dims)(*global_size), (size * dims)(*[side] * dims)
        events = (ptr * min(count, 2))()    # 첫 실행과 마지막 실행의 이벤트
        t0 = time.perf_counter()
        for i in range(count):
            event = (C.byref(events) if i == 0
                     else C.byref(events, C.sizeof(ptr)) if i == count - 1 else None)
            self.cl.clEnqueueNDRangeKernel(self.queue, kernel, dims, None, g, l, 0, None, event)
        self.cl.clFinish(self.queue)
        wall = time.perf_counter() - t0
        # clFinish는 실행이 실패해도 알려 주지 않는 드라이버가 있어서 이벤트로 다시 확인한다.
        self.cl.clWaitForEvents(len(events), events)
        try:
            begin = query(self.cl.clGetEventProfilingInfo, events[0], CL_PROFILING_COMMAND_START)
            end = query(self.cl.clGetEventProfilingInfo, events[-1], CL_PROFILING_COMMAND_END)
            gpu = (end - begin) * 1e-9
        except CLError:
            gpu = 0
        for event in events:
            self.cl.clReleaseEvent(event)
        # GPU 타이머가 더 정확하지만, 실제 경과 시간과 어긋나면 타이머 쪽을 믿지 않는다.
        return gpu if 0.9 * wall <= gpu <= 1.01 * wall else wall


# ── 측정 ──────────────────────────────────────────────────────────────────────

SAMPLE_SECONDS = 0.02       # 표본 하나의 길이. 짧아야 화면이 끊기지 않고 간섭도 피한다.


def measure(run, work, budget=0.5):
    """budget초 동안 run(n)을 되풀이해 초당 처리량을 여러 번 잰다."""
    run(1)                  # 첫 실행에는 준비 시간이 섞이므로 버린다
    n, rates, start = 1, [], time.perf_counter()
    while len(rates) < 5 or time.perf_counter() - start < budget:
        t = run(n)
        if t < SAMPLE_SECONDS / 2:      # 너무 짧으면 버리고 반복 횟수를 늘린다
            n = max(n + 1, int(n * min(16, SAMPLE_SECONDS / t)))
        else:
            rates.append(work * n / t)
    return rates


# 연산 처리량
# 실수는 x += k*y; y += m*x 를 되풀이한다. k = 0.5, m = -0.5면 (x, y)가 타원 위를 돌기만 하므로
# 아무리 반복해도 값이 넘치거나 0으로 사라지지 않는다. 정수는 컴파일러가 1차식을 몇 단계씩 합쳐
# 계산을 줄일 수 있어서, 합칠 수 없는 2차식 x = x*y + k; y = y*x + m 을 쓴다. k는 홀수, m은
# 짝수여야 값이 한곳에 고정되지 않는다.

STEPS = 256                 # 루프 한 바퀴에 펼쳐 넣는 단계 수. 한 단계 = 곱셈-덧셈 2번 = 연산 4개
COMPUTE = {
    # 종류: (계산하는 형, 필요한 확장, k, m, 내보내는 형과 struct 형식, 초깃값 크기에 대한 허용 오차)
    "fp32": ("float", None, 0.5, -0.5, "float", "f", 1e-4),
    "fp64": ("double", "cl_khr_fp64", 0.5, -0.5, "double", "d", 1e-10),
    "fp16": ("half", "cl_khr_fp16", 0.5, -0.5, "float", "f", 5e-2),
    "int32": ("uint", None, 0x9E3779B1, 0x85EBCA76, "uint", "I", 0),
}


def compute_source(kind, width):
    ctype, extension, _, _, out = COMPUTE[kind][:5]
    if kind == "int32":
        arg, step = "uint", "x = x * y + k; y = y * x + m; "
    elif kind == "fp16":    # NVIDIA의 FP16은 사칙연산만 되고 mad() 같은 내장 함수는 안 된다
        arg, step = "float", "x = k * y + x; y = m * x + y; "
    else:
        arg, step = "float", "x = mad(k, y, x); y = mad(m, x, y); "
    return f"""
{f"#pragma OPENCL EXTENSION {extension} : enable" if extension else ""}
typedef {ctype} S;
typedef {ctype}{width if width > 1 else ""} T;
__kernel void compute(__global {out} *out, const {arg} k0, const {arg} m0, const uint loops)
{{
    const T k = (T)((S)k0), m = (T)((S)m0);
    /* each lane starts from its own value, so the compiler cannot merge lanes */
    T x = (T)({", ".join(f"(S){i}" for i in range(width))}) + (S)({arg})(get_global_id(0) % 8);
    T y = (T)((S)1);
    for (uint i = 0; i < loops; i++) {{
        {step * (STEPS // width)}
    }}
    const T r = x + y;
    out[get_global_id(0)] = {"r" if width == 1 else " + ".join(f"r.s{i}" for i in range(width))};
}}
"""


def compute_answer(kind, width, gid):
    """loops = 1일 때 작업 항목 gid가 내야 할 값과 초깃값의 크기를 돌려준다."""
    k, m = COMPUTE[kind][2:4]
    total = scale = 0
    for lane in range(width):
        x, y = lane + gid % 8, 1
        scale += x + y
        for _ in range(STEPS // width):
            if kind == "int32":
                x = (x * y + k) & 0xFFFFFFFF
                y = (y * x + m) & 0xFFFFFFFF
            else:
                x += k * y
                y += m * x
        total += x + y
    return total & 0xFFFFFFFF if kind == "int32" else total, scale


def bench_compute(s, kind):
    _, extension, k, m, _, fmt, tolerance = COMPUTE[kind]
    if extension and extension not in s.dev.extensions:
        return None
    arg = u32 if kind == "int32" else f32
    items = s.dev.units * 16384
    work = items * STEPS * 4
    best, best_run = [0], None
    with s.scope():
        out = s.buffer(items * struct.calcsize(fmt))
        for width in (1, 2, 4):     # GPU마다 유리한 벡터 폭이 달라서 가장 빠른 것을 고른다
            try:
                kernel = s.kernel(compute_source(kind, width), "compute",
                                  out, arg(k), arg(m), u32(1))
            except CLError as e:
                if kind == "fp16" and e.code == -11:    # NVIDIA의 FP16은 드라이버에 따라 거부된다
                    return None
                raise

            def run(loops, kernel=kernel):
                s.set_arg(kernel, 3, u32(loops))
                return s.run(kernel, [items])

            run(1)
            for gid, got in enumerate(s.read(out, 0, f"8{fmt}")):
                want, scale = compute_answer(kind, width, gid)
                if not abs(got - want) <= tolerance * scale:
                    raise WrongResult(f"폭 {width}: {got} (정답 {want})")
            rates = measure(run, work, budget=0.1)
            if max(rates) > max(best):
                best, best_run = rates, run
        return best + measure(best_run, work)


# 메모리와 행렬 시험에는 난수를 넣는다. 메모리를 압축해 다루는 GPU에서는 같은 값이나 규칙적인
# 값을 넣으면 대역폭이 실제보다 높게 나온다.

NOISE_SOURCE = """
uint4 noise(uint i)
{
    i *= 0x9E3779B1u;
    return (i ^ (i >> 15)) * (uint4)(0x85EBCA77u, 0xC2B2AE3Du, 0x27D4EB2Fu, 0x165667B1u);
}
"""


def noise(i):
    """NOISE_SOURCE와 같은 값을 CPU에서 계산한다."""
    i = i * 0x9E3779B1 & 0xFFFFFFFF
    i ^= i >> 15
    return [i * k & 0xFFFFFFFF for k in (0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F, 0x165667B1)]


# GPU 메모리 대역폭
# 배열은 가장 큰 GPU 캐시(128 MB)의 4배인 512 MiB로 잡아 캐시가 아니라 메모리를 재게 한다.

MEMORY_SOURCE = NOISE_SOURCE + """
/* in every block of 1024 elements the second half is the complement of the first half */
__kernel void fill(__global uint4 *a, const uint seed)
{
    const uint i = get_global_id(0) + seed;
    a[get_global_id(0)] = noise(i & ~512u) ^ (uint4)(-(i >> 9 & 1u));
}
/* so these 16 elements always add up to 8 * 0xFFFFFFFF; any other sum is counted in *bad */
__kernel void sum(__global const uint4 *restrict a, __global uint *restrict bad)
{
    const size_t base = get_global_id(0) / 64 * 1024 + get_global_id(0) % 64;
    uint4 t = (uint4)(0u);
    for (uint r = 0; r < 16; r++)
        t += a[base + r * 64];
    if (any(t != (uint4)(0xFFFFFFF8u)))
        atomic_inc(bad);
}
__kernel void copy(__global uint4 *restrict a, __global const uint4 *restrict b)
{
    a[get_global_id(0)] = b[get_global_id(0)];
}
__kernel void triad(__global uint4 *restrict a, __global const uint4 *restrict b,
                    __global const uint4 *restrict c, const uint s)
{
    const size_t i = get_global_id(0);
    a[i] = b[i] + s * c[i];
}
"""


def bench_memory(s, test):
    nbytes = min(512 << 20, s.dev.max_alloc, s.dev.memory // 16) & ~0xFFFFF
    items = nbytes // 16
    seed_a, seed_b, seed_c = 1 << 28, 2 << 28, 3 << 28

    def filled(seed, i):
        """fill 커널이 i번째 원소에 써 넣는 값."""
        i += seed
        return [v ^ (0xFFFFFFFF if i & 512 else 0) for v in noise(i & ~512)]

    with s.scope():
        a, b, c, bad = s.buffer(nbytes), s.buffer(nbytes), s.buffer(nbytes), s.buffer(4)
        s.write(bad, array.array("I", [0]))
        for buf, seed in ((a, 0), (b, seed_b), (c, seed_c)):
            s.run(s.kernel(MEMORY_SOURCE, "fill", buf, u32(seed)), [items])
        # 커널, 인자, 작업 항목 수, 오가는 바이트 수, 끝난 뒤 a[i]에 들어 있어야 할 값
        name, args, count, moved, want = {
            "read": ("sum", (b, bad), items // 16, nbytes, lambda i: filled(0, i)),
            "write": ("fill", (a, u32(seed_a)), items, nbytes, lambda i: filled(seed_a, i)),
            "copy": ("copy", (a, b), items, nbytes * 2, lambda i: filled(seed_b, i)),
            "triad": ("triad", (a, b, c, u32(3)), items, nbytes * 3, lambda i: [
                (v + 3 * w) & 0xFFFFFFFF for v, w in zip(filled(seed_b, i), filled(seed_c, i))]),
        }[test]
        kernel = s.kernel(MEMORY_SOURCE, name, *args)
        rates = measure(lambda n: s.run(kernel, [count], n), moved)
        wrong, = s.read(bad, 0, "I")
        if wrong:
            raise WrongResult(f"합계가 틀린 작업 항목 {wrong}개")
        for i in (0, 777, items // 2, items - 1):
            got = list(s.read(a, i * 16, "4I"))
            if got != want(i):
                raise WrongResult(f"a[{i}] = {got} (정답 {want(i)})")
        return rates


def bench_transfer(s, upload):
    """CPU 메모리와 GPU 메모리 사이의 복사 속도."""
    nbytes = min(256 << 20, s.dev.max_alloc, s.dev.memory // 16) & ~0xFFFFF
    block = random.Random(1).randbytes(1 << 20)
    cl, q = s.cl, s.queue
    with s.scope():
        gpu = s.buffer(nbytes)
        pinned = s.buffer(nbytes, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR)
        host = cl.clEnqueueMapBuffer(q, pinned, 1, CL_MAP_READ | CL_MAP_WRITE, 0, nbytes,
                                     0, None, None)
        blocks = range(host.value, host.value + nbytes, len(block))
        transfer = cl.clEnqueueWriteBuffer if upload else cl.clEnqueueReadBuffer

        def run(n):
            t0 = time.perf_counter()
            for _ in range(n):
                transfer(q, gpu, 1, 0, nbytes, host, 0, None, None)
            return time.perf_counter() - t0

        for address in blocks:
            C.memmove(address, block, len(block))
        cl.clEnqueueWriteBuffer(q, gpu, 1, 0, nbytes, host, 0, None, None)
        rates = measure(run, nbytes)
        C.memset(host, 0, nbytes)
        cl.clEnqueueReadBuffer(q, gpu, 1, 0, nbytes, host, 0, None, None)
        intact = all(C.string_at(address, len(block)) == block for address in blocks)
        cl.clEnqueueUnmapMemObject(q, pinned, host, 0, None, None)
        cl.clFinish(q)
    if not intact:
        raise WrongResult("보낸 데이터와 되돌아온 데이터가 다름")
    return rates


# 행렬 곱: 작업 항목 하나가 결과의 4x4 블록을 맡는다.

MATMUL_N = 2048
MATMUL_SOURCE = NOISE_SOURCE + """
/* 24 random bits per entry: exact in float, between -0.5 and 0.5 */
__kernel void init(__global float4 *a, const uint seed)
{
    a[get_global_id(0)] = convert_float4(noise(get_global_id(0) + seed) >> 8) * 0x1p-24f - 0.5f;
}
__kernel void matmul(__global const float4 *restrict A, __global const float4 *restrict B,
                     __global float4 *restrict C, const uint w)
{
    const uint col = get_global_id(0), row = get_global_id(1) * 4;
    float4 c0 = (float4)(0.0f), c1 = c0, c2 = c0, c3 = c0;
    for (uint k = 0; k < w; k++) {
        const float4 a0 = A[row * w + k], a1 = A[(row + 1) * w + k];
        const float4 a2 = A[(row + 2) * w + k], a3 = A[(row + 3) * w + k];
        const float4 b0 = B[k * 4 * w + col], b1 = B[(k * 4 + 1) * w + col];
        const float4 b2 = B[(k * 4 + 2) * w + col], b3 = B[(k * 4 + 3) * w + col];
        c0 = mad(a0.x, b0, mad(a0.y, b1, mad(a0.z, b2, mad(a0.w, b3, c0))));
        c1 = mad(a1.x, b0, mad(a1.y, b1, mad(a1.z, b2, mad(a1.w, b3, c1))));
        c2 = mad(a2.x, b0, mad(a2.y, b1, mad(a2.z, b2, mad(a2.w, b3, c2))));
        c3 = mad(a3.x, b0, mad(a3.y, b1, mad(a3.z, b2, mad(a3.w, b3, c3))));
    }
    C[row * w + col] = c0;
    C[(row + 1) * w + col] = c1;
    C[(row + 2) * w + col] = c2;
    C[(row + 3) * w + col] = c3;
}
"""


def bench_matmul(s):
    n, w = MATMUL_N, MATMUL_N // 4      # 한 행 = float4 w개
    seed_a, seed_b = 0, 1 << 28

    def entry(seed, row, col):
        return (noise(seed + row * w + col // 4)[col % 4] >> 8) / 2**24 - 0.5

    with s.scope():
        a, b, c = (s.buffer(n * n * 4) for _ in range(3))
        for buf, seed in ((a, seed_a), (b, seed_b)):
            s.run(s.kernel(MATMUL_SOURCE, "init", buf, u32(seed)), [n * w])
        kernel = s.kernel(MATMUL_SOURCE, "matmul", a, b, c, u32(w))
        rates = measure(lambda count: s.run(kernel, [w, w], count), 2 * n**3)
        rng = random.Random(1)
        for _ in range(16):
            i, j = rng.randrange(n), rng.randrange(n)
            want = sum(entry(seed_a, i, k) * entry(seed_b, k, j) for k in range(n))
            got, = s.read(c, (i * n + j) * 4, "f")
            if not abs(got - want) <= 1e-3:
                raise WrongResult(f"C[{i}][{j}] = {got} (정답 {want})")
        return rates


# N-body: 입자 NBODY_N개가 끌어당기는 중력을 표적마다 전부 더한다.

NBODY_N, NBODY_EPS2 = 32768, 1e-4
NBODY_SOURCE = """
__kernel void nbody(__global const float4 *restrict pos, __global float4 *restrict acc,
                    const uint n, const float eps2)
{
    const float4 p = pos[get_global_id(0) % n];
    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    for (uint j = 0; j < n; j++) {
        const float4 q = pos[j];
        const float dx = q.x - p.x, dy = q.y - p.y, dz = q.z - p.z;
        const float inv = native_rsqrt(mad(dx, dx, mad(dy, dy, mad(dz, dz, eps2))));
        const float f = q.w * inv * inv * inv;
        ax = mad(dx, f, ax);
        ay = mad(dy, f, ay);
        az = mad(dz, f, az);
    }
    acc[get_global_id(0)] = (float4)(ax, ay, az, 0.0f);
}
"""


def bench_nbody(s):
    n, items = NBODY_N, s.dev.units * 2048
    rng = random.Random(1)
    bodies = array.array("f", (1 / n if i % 4 == 3 else rng.random() for i in range(n * 4)))
    with s.scope():
        pos, acc = s.buffer(n * 16), s.buffer(items * 16)
        s.write(pos, bodies)
        kernel = s.kernel(NBODY_SOURCE, "nbody", pos, acc, u32(n), f32(NBODY_EPS2))
        rates = measure(lambda count: s.run(kernel, [items], count), items * n)
        for i in (0, 777):
            px, py, pz = bodies[i * 4:i * 4 + 3]
            want = [0.0, 0.0, 0.0]
            for j in range(0, n * 4, 4):
                d = bodies[j] - px, bodies[j + 1] - py, bodies[j + 2] - pz
                f = bodies[j + 3] * (d[0] ** 2 + d[1] ** 2 + d[2] ** 2 + NBODY_EPS2) ** -1.5
                want = [w + v * f for w, v in zip(want, d)]
            got = s.read(acc, i * 16, "3f")
            limit = 0.01 * max(map(abs, want))
            if not all(abs(g - w) <= limit for g, w in zip(got, want)):
                raise WrongResult(f"입자 {i}: {got} (정답 {want})")
        return rates


# 모든 결과는 10억(1e9) 단위로 표시한다.
TESTS = [
    ("연산 처리량", [
        ("fp32", "FP32 단정밀도", "GFLOPS", lambda s: bench_compute(s, "fp32")),
        ("fp64", "FP64 배정밀도", "GFLOPS", lambda s: bench_compute(s, "fp64")),
        ("fp16", "FP16 반정밀도", "GFLOPS", lambda s: bench_compute(s, "fp16")),
        ("int32", "INT32 정수", "GIOPS", lambda s: bench_compute(s, "int32")),
    ]),
    ("GPU 메모리 대역폭", [
        ("mem_read", "읽기", "GB/s", lambda s: bench_memory(s, "read")),
        ("mem_write", "쓰기", "GB/s", lambda s: bench_memory(s, "write")),
        ("mem_copy", "복사", "GB/s", lambda s: bench_memory(s, "copy")),
        ("mem_triad", "Triad (a = b + s*c)", "GB/s", lambda s: bench_memory(s, "triad")),
    ]),
    ("CPU-GPU 전송", [
        ("upload", "CPU에서 GPU로", "GB/s", lambda s: bench_transfer(s, True)),
        ("download", "GPU에서 CPU로", "GB/s", lambda s: bench_transfer(s, False)),
    ]),
    ("응용 계산", [
        ("matmul", f"행렬 곱 {MATMUL_N}x{MATMUL_N}", "GFLOPS", bench_matmul),
        ("nbody", "N-body 중력", "G쌍/s", bench_nbody),
    ]),
]


# ── 페도라 드라이버 안내 ──────────────────────────────────────────────────────

def pci_gpus(root="/sys/bus/pci/devices"):
    """PCI 장치 가운데 GPU(클래스 0x03, 0x12)의 (제조사, 장치) 번호를 찾는다."""
    gpus = []
    for dev in sorted(Path(root).glob("*")):
        try:
            if (dev / "class").read_text()[:4] in ("0x03", "0x12"):
                gpus.append((int((dev / "vendor").read_text(), 16),
                             int((dev / "device").read_text(), 16)))
        except OSError:
            continue
    return gpus


def install_steps(vendor, device):
    """이 GPU에 맞는 페도라용 OpenCL 드라이버 설치 방법. 모르는 제조사면 None."""
    if vendor == 0x1002:
        return """[AMD]
  sudo dnf install mesa-libOpenCL
  (Vega 이후 카드는 대부분 rocm-opencl로도 됩니다. 단, 둘 중 하나만 설치하세요.)"""
    if vendor == 0x8086:
        return """[Intel]
  11세대 CPU 이후의 내장 그래픽과 Arc:  sudo dnf install intel-opencl clinfo
  그 이전 내장 그래픽:                  sudo dnf install mesa-libOpenCL
  (설치해도 Arc가 보이지 않으면 BIOS에서 Resizable BAR를 켜세요.)"""
    if vendor != 0x10DE:
        return None
    if device < 0x1340:     # 케플러 이전
        return """[NVIDIA]
  이 카드는 오래되어 지금 페도라에서 권할 만한 드라이버가 없습니다. 구형 드라이버(470xx, 390xx)를
  설치하면 바탕 화면이 제대로 나오지 않을 수 있습니다: https://rpmfusion.org/Howto/NVIDIA"""
    # 튜링(GTX 16, RTX 20 시리즈)보다 앞선 카드는 최신 드라이버가 지원하지 않는다.
    packages = ("akmod-nvidia xorg-x11-drv-nvidia-cuda" if device >= 0x1E00 else
                "--allowerasing akmod-nvidia-580xx xorg-x11-drv-nvidia-580xx-cuda")
    release = "https://mirrors.rpmfusion.org/{0}/fedora/rpmfusion-{0}-release-$(rpm -E %fedora).noarch.rpm"
    return f"""[NVIDIA]
  Secure Boot를 켠 PC는 먼저 서명 키를 등록하세요: https://rpmfusion.org/Howto/Secure%20Boot
  1. 드라이버가 최신 커널에 맞춰 만들어지도록, 업데이트하고 컴퓨터를 재부팅합니다.
     sudo dnf update
  2. RPM Fusion 저장소를 추가합니다. (이미 했다면 생략)
     sudo dnf install {release.format("free")} {release.format("nonfree")}
  3. 드라이버를 설치합니다.
     sudo dnf install {packages}
  4. 'modinfo -F version nvidia'가 버전을 출력할 때까지 5분쯤 기다렸다가 컴퓨터를 재부팅합니다."""


def driver_help(reason):
    steps = [install_steps(*gpu) for gpu in pci_gpus()]
    if not any(steps):      # GPU를 알아내지 못하면 모두 보여 준다
        steps = [install_steps(vendor, 0xFFFF) for vendor in (0x10DE, 0x1002, 0x8086)]
    unique = dict.fromkeys(step for step in steps if step)
    installed = sorted(icd.stem for icd in Path("/etc/OpenCL/vendors").glob("*.icd"))
    if installed:
        reason += (f"\n이미 설치된 OpenCL 드라이버({', '.join(installed)})가 이 GPU를 지원하지 않거나,"
                   "\nGPU의 커널 모듈이 아직 올라오지 않은 상태입니다.")
    return "\n\n".join([f"{reason}\n페도라에서는 다음과 같이 OpenCL 드라이버를 설치합니다.", *unique])


# ── 실행 ──────────────────────────────────────────────────────────────────────

def pad(text, width):
    """한글이 화면에서 두 칸을 차지하는 것을 고려해 오른쪽을 공백으로 채운다."""
    used = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * (width - used)


def number(value):
    return f"{value:,.0f}" if value >= 1000 else f"{value:,.1f}"


def os_name():
    try:
        return platform.freedesktop_os_release()["PRETTY_NAME"]
    except (OSError, KeyError):
        return platform.platform()


def pick_device(devices, index):
    if index is not None:
        if not 0 <= index < len(devices):
            sys.exit(f"{index}번 장치가 없습니다. --list로 번호를 확인하세요.")
        return devices[index]
    gpus = [d for d in devices if d.is_gpu]
    if not gpus:
        sys.exit(driver_help("OpenCL로 쓸 수 있는 GPU를 찾지 못했습니다."))
    return max(gpus, key=lambda d: (not d.shares_ram, d.memory))    # 외장 GPU 우선


def run_all(dev):
    """모든 항목을 재면서 한 줄씩 출력하고, 결과 목록을 돌려준다."""
    session, results = Session(dev), []
    print(f"\n{pad('', 26)}{'최고':>10}{'중앙값':>9}")
    for title, tests in TESTS:
        print(title)
        for key, label, unit, func in tests:
            print("  " + pad(label, 24), end="", flush=True)
            result = {"id": key, "label": label, "unit": unit}
            try:
                rates = func(session)
            except (CLError, WrongResult) as e:
                result["error"] = str(e)
                print(f"실패: {e}")
            else:
                if rates is None:
                    print("이 GPU나 드라이버가 지원하지 않음")
                else:
                    samples = [r / 1e9 for r in rates]
                    result.update(best=max(samples), median=statistics.median(samples),
                                  samples=samples)
                    print(f"{number(result['best']):>12}{number(result['median']):>12}  {unit}")
            results.append(result)
    return results


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="장치 목록만 출력")
    ap.add_argument("--device", type=int, metavar="N", help="측정할 장치 번호")
    ap.add_argument("--json", type=Path, metavar="파일", help="결과를 JSON으로 저장")
    args = ap.parse_args()
    if args.json and not args.json.absolute().parent.is_dir():
        ap.error(f"{args.json.parent} 폴더가 없습니다")

    try:
        devices = find_devices(load_opencl())
    except OSError:
        sys.exit(driver_help("OpenCL 라이브러리(libOpenCL.so.1)가 없습니다."))
    except CLError as e:
        if e.code != CL_PLATFORM_NOT_FOUND_KHR:
            raise
        devices = []

    if args.list:
        for i, d in enumerate(devices):
            kind = "GPU" if d.is_gpu else "CPU"
            print(f"[{i}] {kind}  {d.name}  ({d.platform}, {d.memory / 2**30:.1f} GiB)")
        if not devices:
            print(driver_help("OpenCL 장치가 없습니다."))
        return 0

    dev = pick_device(devices, args.device)
    print(f"장치      {dev.name}")
    print(f"드라이버  {dev.platform}, {dev.version}, {dev.driver}")
    print(f"사양      연산 유닛 {dev.units}개, 최대 {dev.clock_mhz} MHz, "
          f"메모리 {dev.memory / 2**30:.1f} GiB")
    results = run_all(dev)

    if any(r["median"] < 0.9 * r["best"] for r in results if "best" in r):
        print("\n중앙값이 최고값보다 10% 넘게 낮은 항목이 있습니다. 다른 프로그램이 GPU를 함께 쓰고 있거나"
              "\n온도나 전력 제한으로 클럭이 내려갔을 수 있습니다.")
    if args.json:
        report = {
            "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "os": os_name(), "kernel": platform.release(),
            "device": {"name": dev.name, "platform": dev.platform, "version": dev.version,
                       "driver": dev.driver, "compute_units": dev.units,
                       "max_clock_mhz": dev.clock_mhz, "memory_bytes": dev.memory},
            "results": results,
        }
        try:
            args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8")
        except OSError as e:
            sys.exit(f"\n결과를 저장하지 못했습니다: {e}")
        print(f"\n결과를 {args.json}에 저장했습니다.")
    return 1 if any("error" in r for r in results) else 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        # GPU 리셋으로 드라이버가 프로세스를 죽여도 그때까지의 결과가 남도록 줄마다 내보낸다.
        stream.reconfigure(errors="replace", line_buffering=True)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("\n중단했습니다.")
    except CLError as e:
        sys.exit(f"OpenCL 오류로 측정을 시작하지 못했습니다.\n{e}")
