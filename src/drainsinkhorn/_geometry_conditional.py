"""Native CUDA WHILE for reusable adaptive geometry inference.

Optional cuda-bindings/NVRTC dependency, loaded only for an explicit plan.
The body reuses tiled geometry LSE and the independent actual-P verifier.
Device-side stopping uses masked commits on the full grid; it does not compact.
"""

import ctypes
import os
import weakref
from pathlib import Path
from dataclasses import replace

import torch

from ._geometry_graph import GeometrySolvePlan
from ._geometry_triton import geometry_lse_update_prepared
from .batch import _geometry_residuals


def _checked(result):
    if int(result[0]):
        raise RuntimeError(str(result[0]))
    return result[1] if len(result) == 2 else result[1:]


def _release(runtime, driver, body_capture, executable, graph, module):
    runtime.cudaGraphExecDestroy(executable)
    runtime.cudaGraphDestroy(graph)
    body_capture.reset()
    driver.cuModuleUnload(module)


class GeometryConditionalSolvePlan(GeometrySolvePlan):
    """Own fixed geometry and captured scratch; marginals/reg may change.

    Construction compiles a tiny conditional setter for the actual GPU.
    Use sequentially on the owning device. Outputs are independent snapshots.
    ``close()`` releases native resources; garbage collection also releases them.
    """

    @torch.no_grad()
    def __init__(
        self, geometry, a=None, b=None, *, reg=0.1, tol=1e-4, max_iter=1000, check_every=10, autotune=None
    ):
        from cuda.bindings import runtime as r, driver as d, nvrtc as n

        self.r, self.d = r, d
        if os.name == "nt":
            self.dll_dir = os.add_dll_directory(str(Path(torch.__file__).parent / "lib"))
        first = self._initialize(
            geometry,
            a,
            b,
            reg=reg,
            iterations=None,
            tol=tol,
            max_iter=max_iter,
            check_every=check_every, autotune=autotune,
        )
        self.p = self.prepared
        self.cap, self.check_every = max_iter, check_every
        self.f, self.g = torch.zeros_like(self.a), torch.zeros_like(self.b)
        self.tf, self.tg = torch.empty_like(self.a), torch.empty_like(self.b)
        self.alive = torch.ones(self.p.batch, device=self.device, dtype=torch.bool)
        self.depths = torch.full((self.p.batch,), self.cap, device=self.device, dtype=torch.long)
        self.step = torch.zeros((), device=self.device, dtype=torch.int32)
        self.flag = torch.ones((), device=self.device, dtype=torch.int32)
        self.ids = torch.arange(self.p.batch, device=self.device)
        with torch.cuda.device(self.device):
            self._capture(r, d, n)
        self._release_native = weakref.finalize(
            self, _release, r, d, self.body_capture, self.executable, self.native_graph, self.module
        )
        self.captured = replace(
            first,
            f=self.f,
            g=self.g,
            output=(self.f, self.g),
            residual=self.residual,
            row_residual=self.row,
            column_residual=self.col,
            converged=self.converged,
            iterations_per_problem=self.depths,
            active_width_trace=(self.p.batch,),
            logical_active_width_trace=None,
            active_ids_trace=None,
            host_synchronizations=0,
            completion="masked",
            backend="triton-geometry-cuda-while",
            _cost=self.p,
            _epsilon=self.epsilon,
            execution_details={
                "control_flow": "native CUDA WHILE",
                "width_policy": "full-grid masked commits",
            },
        )

    def _capture(self, r, d, n):
        # CUDA intrinsic declaration follows NVIDIA Warp compile_conditional_module:
        # https://github.com/NVIDIA/warp/blob/main/warp/native/warp.cu
        source = b"""
typedef __device_builtin__ unsigned long long cudaGraphConditionalHandle;
extern "C" __device__ __cudart_builtin__ void cudaGraphSetConditional(cudaGraphConditionalHandle, unsigned int);
extern "C" __global__ void advance_condition(cudaGraphConditionalHandle state, const int* live) {
    cudaGraphSetConditional(state, (unsigned int)(*live != 0));
}
"""
        program = _checked(n.nvrtcCreateProgram(source, b"drain_condition.cu", 0, [], []))
        props = torch.cuda.get_device_properties(self.device)
        options = [f"--gpu-architecture=sm_{props.major}{props.minor}".encode()]
        code = n.nvrtcCompileProgram(program, len(options), options)
        if int(code[0]):
            size = _checked(n.nvrtcGetProgramLogSize(program))
            log = b" " * size
            _checked(n.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.decode())
        binary = b" " * _checked(n.nvrtcGetCUBINSize(program))
        _checked(n.nvrtcGetCUBIN(program, binary))
        _checked(n.nvrtcDestroyProgram(program))
        self.module = _checked(d.cuModuleLoadData(binary))
        self.setter = _checked(d.cuModuleGetFunction(self.module, b"advance_condition"))
        self.native_graph = _checked(r.cudaGraphCreate(0))
        self.handle = _checked(r.cudaGraphConditionalHandleCreate(self.native_graph, 1, 1))
        params = r.cudaGraphNodeParams()
        params.type = r.cudaGraphNodeType.cudaGraphNodeTypeConditional
        params.conditional.handle = self.handle
        params.conditional.type = r.cudaGraphConditionalNodeType.cudaGraphCondTypeWhile
        params.conditional.size = 1
        self.node = _checked(r.cudaGraphAddNode(self.native_graph, None, 0, params))
        body_graph = params.conditional.phGraph_out[0]
        # Warm the identical math before capture; never invoke setter outside a
        # conditional graph. The body allocations are owned by Torch's pool.
        self._body()
        self._reset()
        torch.cuda.synchronize()
        self.body_capture = torch.cuda.CUDAGraph(keep_graph=True)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.graph(self.body_capture, stream=stream):
            self._body()
            handle = ctypes.c_uint64(int(self.handle))
            flag = ctypes.c_void_p(self.flag.data_ptr())
            arguments = (ctypes.c_void_p * 2)(ctypes.addressof(handle), ctypes.addressof(flag))
            _checked(
                d.cuLaunchKernel(
                    self.setter,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    0,
                    stream.cuda_stream,
                    ctypes.addressof(arguments),
                    0,
                )
            )
        _checked(
            r.cudaGraphAddChildGraphNode(body_graph, None, 0, self.body_capture.raw_cuda_graph())
        )
        self.executable = _checked(r.cudaGraphInstantiateWithFlags(self.native_graph, 0))

    def _reset(self):
        self.f.zero_()
        self.g.zero_()
        self.alive.fill_(True)
        self.depths.fill_(self.cap)
        self.step.zero_()
        self.flag.fill_(1)

    def _body(self):
        loga, logb = self.a.log(), self.b.log()
        for _ in range(self.check_every):
            active = self.alive & (self.step < self.cap)
            geometry_lse_update_prepared(self.p, self.g, loga, self.epsilon, self.tf, self.ids)
            self.f.copy_(torch.where(active[:, None], self.tf, self.f))
            geometry_lse_update_prepared(
                self.p.swapped(), self.f, logb, self.epsilon, self.tg, self.ids
            )
            self.g.copy_(torch.where(active[:, None], self.tg, self.g))
            self.step.add_(1)
        self.row, self.col, self.residual = _geometry_residuals(
            self.p, self.f, self.g, self.a, self.b, self.epsilon
        )
        self.converged = self.residual <= self.tolerance
        self.depths.copy_(
            torch.where(self.alive & self.converged, self.step.clamp(max=self.cap), self.depths)
        )
        self.alive.logical_and_(~self.converged)
        self.flag.copy_((self.alive.any() & (self.step < self.cap)).to(torch.int32))

    def _replay(self):
        if not self._release_native.alive:
            raise RuntimeError("this geometry graph plan is closed")
        self._reset()
        _checked(
            self.r.cudaGraphLaunch(
                self.executable, torch.cuda.current_stream(self.device).cuda_stream
            )
        )

    def close(self):
        """Finish queued work and release the native graph/module."""
        torch.cuda.synchronize(self.device)
        self._release_native()
